# Awex的零冗余权重交换：把不一致的并行布局算成超矩形交集，再把数据写进推理端已有的显存

去年调GRPO的时候，我遇到过一个很小但很烦的等待：推理侧还在用上一版权重生成，训练侧已经更新完参数，负责把权重推过去的脚本却要先落一份HuggingFace格式的checkpoint，再让推理引擎重新加载。落盘、读盘、重建模型，整套流程不涉及梯度计算，却阻塞在每一步rollout之前。后来我开始看Awex，想弄明白两件事：训练侧用TP=4、PP=2，推理侧用TP=2、PP=1时，它怎么知道每个推理rank到底需要哪一块；以及它为什么敢说自己能"原地更新"推理模型已经占着的那块显存。

之前读AReaL时我写过[《AReal Code Walk Through》](../areal/code-walk-through_CN.md)，[权重更新机制](../sys-design/readme-1.md)把那类"训练完怎么把参数交给推理"的一般性设计讲得很细，[异步RL训练基础设施的横评](../async-rl-training-landscape/readme.md)也在"权重回传"这个维度上比较过多种做法。不过那些文章大多把权重同步当作训练与推理之间的一个接口来谈，没有把某一套实现从头到尾拆到**分片坐标、传输计划和GPU内存写入**这一层。**本篇就只走Awex这一个实现：当训练与推理的并行布局不一致时，它如何只传每个推理rank真正需要的切片，并把这些字节写进已有的参数张量里。** 文中涉及Awex的"Unified Weight Adaptation Layer"时，我把它当作一条横跨converter、分片策略、元数据与计划的适配层来理解，而不是某一个类。

路线图如下：

1. 先用"命名/布局/分片拓扑"三处不一致解释为什么全量广播不够，并定义全局坐标、超矩形交集与原地更新；
2. 用一个TP=4、PP=2到TP=2、PP=1的账本，算出哪些分片该由谁发给谁；
3. 沿元数据、传输计划、NCCL P2P、原地写入与格式转换五段源码把主路径串起来；
4. 收束到Unified Weight Adaptation Layer的职责边界、边界条件与验证范围。

> 一句话版本：Awex把训练与推理两侧的参数都翻译到"HuggingFace命名 + 全局未分片坐标"这套统一语言里，把每个分片看成全局参数空间中的一个轴对齐超矩形，用区间交集算出精确到slice的P2P传输计划；训练端在发送前完成格式转换与重切分，推理端把`irecv`的目标直接指向已有参数张量的view，连续时零分配、非连续时退化为临时buffer加`copy_`。**零冗余说的不是"没有临时内存"，而是"每个目标字节恰好被写入一次"。**

## 1. 三处不一致与一条统一坐标轴

### 1.1 训练和推理对"同一个参数"的理解并不一样

把训练侧的Megatron和推理侧的vLLM/SGLang放在一起，同一个参数至少有三层对不上：

1. **命名空间不同**。Megatron侧可能是`decoder.layers.0.self_attention.linear_qkv.weight`，推理侧可能是`model.layers.0.self_attn.qkv_proj.weight`；Qwen、Bailing、MLA等架构还有各自的命名习惯。
2. **张量布局不同**。最典型的是QKV：Megatron的compact GQA按KV group交错存放`[Q_group0, K0, V0, Q_group1, K1, V1, ...]`，而推理引擎期望连续的`[Q_all, K_all, V_all]`。这不是简单切片，而是跨KV group的重排。
3. **分片拓扑不同**。训练侧TP=4时，`q_proj.weight`的第0维被切成四段；推理侧TP=2时同一参数被切成两段。训练rank 0与推理rank 0持有的并不是同一块数据，推理rank 0需要从训练rank 0和rank 1各收一半；PP还会把不同层分布到不同rank上。

如果只做全量广播，每个推理rank都得接收并丢弃大量用不到的字节；如果先AllGather到每个rank再本地切片，则要额外准备一份完整参数；如果走文件系统，又引入落盘与重加载的延迟。Awex的取舍是把这件事拆成两个正交问题：**"每个参数在哪里"由一套全局坐标描述，"怎么搬"由一种P2P传输实现。** 前者让不同并行策略下的分片可以比较，后者只负责把交集区域从发送端搬到接收端。

### 1.2 从文件到P2P：四种做法的取舍

| 方案 | 数据路径 | 主要代价 | 什么时候够用 |
| --- | --- | --- | --- |
| 文件落盘再加载 | 训练侧保存HF权重，推理侧重新加载 | 落盘/读盘I/O、额外存储、推理侧重建或重加载开销 | 离线评测、跨集群迁移、需要持久化时 |
| 全量广播/集合通信 | 每个训练rank或root把参数广播给所有推理rank | 异构TP/PP下大量冗余字节；推理rank需要大buffer | 训练与推理TP一致、模型较小 |
| AllGather后本地切片 | 先在通信组内凑齐完整参数，再各自切片 | 额外一份完整参数的内存与通信 | 对显存不敏感的实验环境 |
| 元数据+交集计划+P2P+原地写入 | 只用P2P发送交集区域，`irecv`直接落入已有参数存储 | 需要元数据交换、转换器、计划构建与P2P协调 | 训练/推理并行策略不同、延迟与显存敏感的生产回路 |

Awex仓库里仍然保留着文件后端（`FileWeightExchangeReader`/`FileWeightExchangeWriter`，见[weights_reader.py:87-100](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L87-L100)与[weights_writer.py:68-83](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L68-L83)），所以"文件"并不是被废弃的旧方案，而是按`comm_backend`选择的一条旁路。本文聚焦`comm_backend="nccl"`（或HCCL）的非colocate主路径，文件、AState、colocate与权重校验只在边界一节提及。

### 1.3 四个概念

**统一坐标系。** 每个分片带一张"身份证"（`ParameterShardMeta`）：参数名、形状、dtype、分片类型、在全局参数中的起始偏移`global_offset`、所属rank等（[weight_meta.py:32-69](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/weight_meta.py#L32-L69)）。训练与推理各自独立地从自己的模型里算出这些信息，但同一个参数在两侧的`global_shape`必须一致，于是两侧的`global_offset`落在同一套坐标里。**这也是为什么传输计划不需要全局协调：只要两边都对同一个参数给出同一套坐标系，每个rank在本地就能算出跟自己有关的交集。**

**超矩形交集。** 一个分片在全局张量中占据一个`[start_offset, end_offset)`的轴对齐超矩形。训练分片与推理分片在所有维度上都重叠的部分，才需要传输；交集形状`overlap_shape`与两侧各自的相对切片`train_slices`、`inf_slices`，构成一个`CommunicationOperation`（[transfer_plan.py:38-56](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L38-L56)）。

**零冗余。** 目标是"每个目标字节恰好被写入一次"：既不重复传输，也不遗漏。源码里最直接的可运行验证来自一个纯CPU模拟测试：它用`write_mask`断言每个推理分片的目标切片在计划里只被写一次、最后拼出的完整张量与ground truth完全相等（[test_transfer_plan_cpu_sim.py:144-168](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/tests/test_transfer_plan_cpu_sim.py#L144-L168)）。我在本地跑了这个测试，3个参数化场景全部通过（详见§2.3）。

**原地更新。** 推理引擎启动时已经为参数分配了GPU显存。Awex在建立元数据时把"HuggingFace参数名"映射到推理模型里真实存在的`nn.Parameter`对象（[weights_reader.py:727-732](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L727-L732)）；接收权重时，`recv`的目标张量是这个live parameter的一个切片view。**只要这个view在内存里连续，NCCL的`irecv`就能直接把数据写进参数原有的底层存储，不额外分配参数大小的buffer。** 如果切片在内存中不连续（典型是沿列切分），才退化为"放进连续临时buffer，再`copy_`回view"。

这四个概念对应四个问题：怎么描述（元数据）、送什么（交集计划）、怎么送（P2P）、写到哪（live tensor view）。后文的主路径基本就是沿着这四个问题展开。

## 2. 场景：一笔TP=4、PP=2到TP=2、PP=1的账

### 2.1 一个参数的重叠表

先只看一个参数，把"交集"这件事算清楚。假设`model.layers.0.attention.query_key_value_proj.weight`的全局形状是`[4096, 4096]`，按第0维切分（`_default_parameter_sharding_dimensions`显式列出了`query_key_value.weight`、`q_proj.weight`、`k_proj.weight`、`v_proj.weight`等为0，见[param_sharding.py:38-75](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L38-L75)；像`query_key_value_proj.weight`与`qkv_proj.weight`本身不在该字典中，而是在`get_default_sharding_dim()`里命中未知参数兜底`return 0`，见[param_sharding.py:106-117](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L106-L117)）：

- 训练TP=4：每个rank持有`[1024, 4096]`，`global_offset`依次是`(0,0)`、`(1024,0)`、`(2048,0)`、`(3072,0)`；
- 推理TP=2：rank 0持有`[2048, 4096]`、偏移`(0,0)`；rank 1持有`[2048, 4096]`、偏移`(2048,0)`。

把两组区间做交集，得到四个操作：

| 发送方（训练rank） | 接收方（推理rank） | overlap区间（第0维） | 发送端切片 | 接收端切片 |
| --- | --- | --- | --- | --- |
| rank 0 | rank 0 | `[0, 1024)` | `[0:1024, :]` | `[0:1024, :]` |
| rank 1 | rank 0 | `[1024, 2048)` | `[0:1024, :]` | `[1024:2048, :]` |
| rank 2 | rank 1 | `[2048, 3072)` | `[0:1024, :]` | `[0:1024, :]` |
| rank 3 | rank 1 | `[3072, 4096)` | `[0:1024, :]` | `[1024:2048, :]` |

这个表里有两个容易忽略的点。**第一，发送端与接收端的切片偏移可以不同**：训练rank 1在自己的分片里从0开始切出1024行，而推理rank 0要把它写到自己的`[1024:2048)`位置。**第二，一个训练rank可以服务多个推理rank，一个推理rank也可以接收多个训练rank的切片**，路由关系完全由坐标交集推导，不需要手写映射。上面的数字是按固定全局形状与TP切分推导的示例，不是实测结果；它们对应的是代码里`_find_overlapping_regions()`与`_build_region_communication_plan()`的输入输出。

### 2.2 PP、全局层号与联合进程组

PP带来的是另一种坐标对齐问题。训练侧使用Megatron的local layer id，每个PP stage都从0重新编号；推理侧（尤其是PP=1时）看到的是全局层号。如果直接把名字拿来匹配，stage 1的`layers.0`就会被错配成推理侧的`layers.0`。Awex在元数据阶段就把训练侧层号规范化成全局层号：`_process_mcore_pp_name()`用`(pp_rank, vp_stage)`查`pp_stage_layer_id_map`，把local id替换成global id（[mcore_converter.py:327-364](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L327-L364)）；映射本身由`_build_pp_stage_layer_id_map()`在收集完全部rank的参数名之后构建（[train_meta_resolver.py:240-279](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/train_meta_resolver.py#L240-L279)）。举例来说，若40层模型按20/20均分给两个PP stage，stage 1的local layer 0会被改写成`layers.20`；这个20/20只是示意，实际切分由Megatron的pipeline layout或split配置决定（[mcore_converter.py:271-324](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L271-L324)）。**层号一旦全局化，传输计划就只用看全局名字与坐标，PP stage的差异自然退化成"哪些rank持有这个参数的分片"。**

PP还改变了通信组里的rank编号。权重交换使用一个独立于训练组和推理组的联合进程组：推理rank从0开始编号，训练rank使用`infer_world_size + global_rank`作为transfer rank，组大小为`infer_world_size + train_world_size`（[transfer_plan.py:435-442](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L435-L442)、[weights_writer.py:155-160](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L155-L160)）。假设训练world_size=8、推理world_size=2，联合组就是10个rank：推理0/1，训练2到9；训练rank 0的transfer rank是2。这个组在初始化时通过`init_weights_update_group()`单独建立（[process_group.py:199-247](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/util/process_group.py#L199-L247)），不复用训练或推理已有的集合通信组。

把§2.1的TP超矩形交集账本与本节的PP全局层号映射合在一起，两侧分片在统一坐标系下的对齐过程如图2-1所示。

<div align="center">
  <img src="./pics/hyper-rectangle-intersection.svg" alt="Awex超矩形分片交集（TP=4到TP=2，全局形状[4096,4096]）与PP局部层号全局化映射示意" width="100%">
</div>

**图2-1：TP=4到TP=2的超矩形交集计算与PP局部层号全局化映射。**

### 2.3 计划层面的零冗余已经被CPU测试锁住

我跑了一遍仓库里的`test_transfer_plan_cpu_sim.py`。这个测试不启动GPU，也不发NCCL，而是构造一维分片的元数据，让`TransferPlanBuilder`生成计划，然后按`train_slices`/`inf_slices`在CPU张量上模拟拷贝，同时维护每个推理分片的`write_mask`：

- 每个目标slice在写入前`assert not dst_written_view.any()`，保证不会被重复写；
- 全部操作结束后`assert written.all()`，保证不会漏写；
- 最后按推理分片的全局偏移拼装，断言等于ground truth（[test_transfer_plan_cpu_sim.py:144-168](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/tests/test_transfer_plan_cpu_sim.py#L144-L168)）。

参数化覆盖三种映射：1→2拆分、2→1合并、2→2的不均匀多对多重叠（[test_transfer_plan_cpu_sim.py:171-209](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/tests/test_transfer_plan_cpu_sim.py#L171-L209)）。本地运行结果为`3 passed`。这组用例验证的是**计划层的覆盖关系**，NCCL传输与真实模型权重更新则属于多GPU集成测试范畴（完整验证边界见§5）。

### 2.4 驱动问题

把"一个参数的交集表"和"PP层号/联合rank编号"放在一起，开篇那个问题就可以问得更精确了：

> **当训练与推理的并行布局不一致时，Awex如何用一套共享坐标描述两侧分片、把重叠区域变成确定性的P2P操作，并让接收端把数据直接写进模型已有的参数张量？这套机制在哪些条件下会退化成临时buffer、重新洗牌或额外集合通信，边界又在哪里？**

下面按"元数据 → 传输计划 → 通信执行 → 原地更新 → 格式转换"的顺序拆源码。前两段回答"送什么"，后三段回答"怎么送、写到哪、送之前要变成什么样"。

## 3. 代码：从元数据到recv-into-view

### 3.1 元数据：把分片摆进全局坐标系

`awex/meta/weight_meta.py`定义了三个层次：`ParameterShardMeta`描述单个分片，`ParameterReplicaMeta`把组成一个完整逻辑副本的分片放在一起，`ParameterMeta`表示一个参数的全部副本与分片（[weight_meta.py:32-103](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/weight_meta.py#L32-L103)）。最关键的字段是：

```python
    tp_rank: int
    attn_tp_rank: int
    pp_rank: int
    ep_rank: int
    ep_tp_rank: int
    global_rank: int
    world_size: int
    engine_rank: int
    name: str
    shape: Tuple[int, ...]
    numel: int
    dtype: torch.dtype
    global_offset: Tuple[int, ...] = field(default_factory=tuple)
    sharding_type: ShardingType = ShardingType.NO_SHARDING
    num_shards: int = 1
    sharding_dim: int = 0
    cp_rank: int = 0
    cp_size: int = 1
    cp_mode: str = "none"
```

这些字段里，`global_offset`与`sharding_type`/`sharding_dim`是传输计划真正会消费的：前者给出分片在全局张量里的起点，后两者决定分片如何分组为副本、沿哪一维求和得到`global_shape`。`engine_rank`支持多个推理实例共用同一套元数据（多引擎时按`engine_rank`区分推理副本）；`tp_rank`/`attn_tp_rank`/`ep_rank`/`ep_tp_rank`用于把不同并行轴上的分片归到同一个逻辑副本。

真正把这些字段填出来的是`ParamMetaResolver._build_params_meta()`（[meta_resolver.py:73-212](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_resolver.py#L73-L212)）。它的五步可以概括为：

1. 收集所有rank的原始参数信息（名称、shape、numel、dtype、rank_info）；
2. 对每个参数名调用`_get_sharding_info()`，得到`(ShardingType, sharding_dim, num_shards)`；
3. 按分片类型把分片分组为replica：`NO_SHARDING`时每个rank各自构成一个replica；`TP_SHARDING`按`tp_rank`分组；`DP_TP_SHARDING`按`attn_tp_rank`；`EP_TP_SHARDING`按`ep_tp_rank`；`EP_SHARDING`按`ep_rank`（[meta_resolver.py:124-170](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_resolver.py#L124-L170)）；
4. 沿`sharding_dim`对第一个replica的分片形状求和，得到全局形状；
5. 对每个replica中的分片沿`sharding_dim`累加，得到`global_offset`。

第4、5步是坐标系的来源，源码只有十几行（[meta_resolver.py:171-196](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_resolver.py#L171-L196)）：

```python
        for name, shards in param_shards.items():
            dtype = shards[0].dtype
            num_dims = len(shards[0].shape)
            first_replica = replicas[name][0]
            sharding_dim = shards[0].sharding_dim
            # only sum up the sharding dimension, other dimensions are the same as the first replica
            global_shape = tuple(
                (
                    sum(shard.shape[i] for shard in first_replica)
                    if i == sharding_dim
                    else first_replica[0].shape[i]
                )
                for i in range(num_dims)
            )
            global_numel = sum(shard.numel for shard in first_replica)
            # Compute global offsets per replica, not across all shards
            for replica in replicas[name]:
                prev_offsets = [0] * num_dims
                for shard in replica:
                    shard.global_offset = tuple(prev_offsets)
                    for i in range(num_dims):
                        if i == sharding_dim:
                            prev_offsets[i] += shard.shape[i]
                        else:
                            prev_offsets[i] = shard.global_offset[i]
```

读这段代码时有两个细节值得注意。**一是`global_offset`是"按replica分别算"的**，不同replica里的第一个分片都从`(0,0)`开始，所以同一参数有多个副本时，每个副本各自拥有一套相同的坐标，传输计划再通过replica分配决定由哪个训练副本服务哪个推理副本（[transfer_plan.py:300-370](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L300-L370)）。**二是非分片维度的偏移在循环里被显式写成`prev_offsets[i] = shard.global_offset[i]`**，这等价于保持0；如果以后有2D分片（例如`EP_TP_SHARDING`同时有一个沿dim0的expert维和一个沿dim1的TP维），这段逻辑仍然只沿单一`sharding_dim`累加，2D分片如何表示需要结合`sharding_dim`的具体传播方式来看，不能直接假设它支持任意多维同时切分。

分片类型来自`ShardingStrategy.get_sharding_strategy()`的**名称匹配**（[param_sharding.py:252-289](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L252-L289)）：

- `tp_size == 1`时直接返回`NO_SHARDING`；
- 否则按顺序匹配：layernorm/norm→`NO_SHARDING`；embedding/lm_head→各自策略；expert_bias→`NO_SHARDING`；`shared_experts`→共享专家策略；`expert`→专家策略；`gate.weight`/`router.weight`→`NO_SHARDING`；`mlp`→MLP策略；`attention`→注意力策略；
- 如果都不匹配，当前基线在`tp_size > 1`时返回`TP_SHARDING`（`sharding_dim`取默认映射，未命中映射表时兜底返回0）；只有`tp_size == 1`才返回`NO_SHARDING`（[param_sharding.py:257-262](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L257-L262)、[param_sharding.py:286-289](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L286-L289)）。

分片维度由一张静态表决定：`q_proj.weight`/`gate_proj.weight`等取0，`o_proj.weight`/`down_proj.weight`等取1，`experts.w13_weight`/`w2_weight`取0/1；查找时先用最后两段（如`q_proj.weight`），再用最后一段，最后兜底返回0（[param_sharding.py:38-117](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L38-L117)）。`ShardingStrategy`本身可以被模型子类覆盖，`get_sharding_strategy_builder()`再按`engine_name`选择mcore/sglang/vllm的实现（[param_sharding.py:317-346](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L317-L346)）。**这是一套"按名字猜布局"的务实设计：无需运行时图分析，也不依赖process group拓扑，但新模型若引入不遵循这些关键词的参数名或非标准布局，需要提供自定义策略。**

两侧元数据通过`MetaServer`一次性交换。推理侧的`WeightsReader._initialize()`收集本实例所有TP worker的参数元数据，发布`infer_conf`（包含推理引擎配置、`infer_atten_tp_size`、`infer_world_size`、期望的PP rank等）与`infer_params_meta`，再取回`training_params_meta`（[weights_reader.py:172-243](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L172-L243)）；训练侧的`WeightsExchangeShardingWriter._initialize()`反向操作，取`infer_conf`与`infer_params_meta`，发布`training_params_meta`，并在rank 0把推理元数据广播给其他训练rank（[weights_writer.py:143-235](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L143-L235)）。`MetaServer`是一个aiohttp内存KV服务（[meta_server.py:45-75](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_server.py#L45-L75)），客户端通过带退避的轮询等待key出现（[meta_server.py:552-582](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_server.py#L552-L582)）。元数据只在初始化时交换一次；每个step不再重新传元数据。

推理侧的参数元数据不是直接在控制进程里对模型做`all_gather_object`，而是通过`execute_task_in_model_worker()`把可序列化的任务注到每个TP worker里执行（[weights_reader.py:221-243](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L221-L243)）；随后`_init_in_tp_worker()`在每个worker里创建`NCCLWorkerWeightsReader`并调用其`initialize()`（[weights_reader.py:245-299](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L245-L299)）。训练侧的元数据收集同样在训练rank内先`all_gather_object`（[train_meta_resolver.py:115-199](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/train_meta_resolver.py#L115-L199)），所以在`_build_params_meta()`里能看到全部rank的原始信息。**两侧"全局视图"的构造方式不同，但对齐点是一样的：输出都是HF命名空间下、带全局坐标的`ParameterMeta`列表。**

### 3.2 传输计划：交集、切片与确定性顺序

`TransferPlanBuilder`的入口是`build_local_transfer_plan(inference_weights_meta, training_weights_meta, global_transfer_rank)`（[transfer_plan.py:584-687](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L584-L687)）。它先按参数名取交集，要求"训练侧有的参数在推理侧必须能找到"，推理侧多出来的参数只有在属于已知别名时才会被忽略（[transfer_plan.py:205-251](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L205-L251)）；对每个公共参数，先按replica做轮询分配，再对分配好的训练replica与推理replica做分片级交集。

核心交集在`_find_overlapping_regions()`（[transfer_plan.py:444-486](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L444-L486)）：

```python
        for inf_shard_offset in inference_map:
            for train_shard_offset in training_map:
                # Check if shards overlap in all dimensions
                overlap_start = []
                overlap_end = []
                has_overlap = True

                for dim in range(len(inf_shard_offset.start_offset)):
                    start = max(
                        inf_shard_offset.start_offset[dim],
                        train_shard_offset.start_offset[dim],
                    )
                    end = min(
                        inf_shard_offset.end_offset[dim],
                        train_shard_offset.end_offset[dim],
                    )

                    if start >= end:
                        has_overlap = False
                        break

                    overlap_start.append(start)
                    overlap_end.append(end)

                if has_overlap:
                    overlapping_regions.append(
                        OverlapRegion(
                            inference_shard=inf_shard_offset,
                            training_shard=train_shard_offset,
                            overlap_start=tuple(overlap_start),
                            overlap_end=tuple(overlap_end),
                        )
                    )
```

这段循环是纯CPU计算：对每一对（推理分片、训练分片），逐维取区间端点最大值与最小值，任何一维不重叠就提前退出。`_create_shard_offset_for_replica()`负责把每个分片转换成`ShardOffset`，其`end_offset`由`global_offset + shape`得到（[transfer_plan.py:372-433](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L372-L433)）；`global_transfer_rank`非空时，它还会跳过不属于当前replica的分片与分配关系，这就是大模型下的剪枝基础。

每个交集区域会被转换成一条`CommunicationOperation`。切片的计算不复杂，但容易在偏移上写错（[transfer_plan.py:505-555](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L505-L555)）：

```python
        # Calculate relative offsets within each shard
        for i in range(len(overlap_start)):
            reused_shape_obj[i] = overlap_start[i] - inf_shard_offset.start_offset[i]
        inf_relative_offset = tuple(reused_shape_obj)

        for i in range(len(overlap_start)):
            reused_shape_obj[i] = overlap_start[i] - train_shard_offset.start_offset[i]
        train_relative_offset = tuple(reused_shape_obj)

        # Create conversion functions for both training (sender) and inference (receiver)
        # Each side may need to slice if their shard is larger than the overlapping region
        for i in range(len(reused_shape_obj)):
            reused_shape_obj[i] = slice(
                train_relative_offset[i], train_relative_offset[i] + overlap_shape[i]
            )
        train_slices = tuple(reused_shape_obj)
        for i in range(len(reused_shape_obj)):
            reused_shape_obj[i] = slice(
                inf_relative_offset[i], inf_relative_offset[i] + overlap_shape[i]
            )
        infer_slices = tuple(reused_shape_obj)
```

`inf_relative_offset`与`train_relative_offset`分别把全局交集起点换算回各自分片内的相对位置，再生成`slice(start, start + overlap_shape)`。发送方与接收方拿到的是同一组`train_slices`/`inf_slices`：**这两个元组在初始化期就算好，每个step只做`tensor[slices]`，不重新做几何计算。** 这段代码里有一个容易踩坑的局部细节：`reused_shape_obj`由外层按replica分配，并传入`_create_shard_offset_for_replica()`与`_build_region_communication_plan()`复用（[transfer_plan.py:342-368](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L342-L368)），在函数内被反复覆盖并靠`tuple()`快照避免别名问题。这种写法减少了列表分配，但可读性较差，修改调用顺序时需要格外小心。

计划的确定性由两处排序保证：`_group_operations_by_rank()`把操作按对端rank分组，组内按`(send_shard_meta.name, send_offset, recv_offset)`排序，对端rank也按键排序（[transfer_plan.py:559-582](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L559-L582)）；构建完成后只保留当前rank参与的操作（训练保留`send_rank == global_transfer_rank`，推理保留`recv_rank == global_transfer_rank`），再按对端分组（[transfer_plan.py:639-655](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L639-L655)）。

当总分片数超过`prune_threshold = 10000`时，构建走"逐rank剪枝"分支：只计算当前transfer rank相关的一侧分片，再传入`global_transfer_rank`做过滤；否则走全局构建（[transfer_plan.py:612-629](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L612-L629)）。无论走哪条分支，每个rank都独立执行同一套确定性算法，因此发送端和接收端不需要额外协调就能得到互相配对的计划。`TransferPlan`的`operations`与`inter_operations`是同一份字典的别名，`__post_init__`会把两者同步（[transfer_plan.py:59-90](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L59-L90)），场景里所有消费方目前都通过`operations`访问。

### 3.3 NCCL P2P：把计划变成send/recv

计划只描述"哪块数据从哪到哪"，真正发出去要构造成`P2POp`。发送端在`nccl_build_send_ops()`里做一次**按接收rank轮询的调度**（[nccl_comm.py:378-444](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L378-L444)）：

```python
    while len(unfinished_ranks) > 0:
        finished_ranks = set()
        for recv_rank in sorted(unfinished_ranks):
            operations = transfer_plan.operations[recv_rank]
            progress = send_progress[recv_rank]
            num_operations = len(operations)
            if progress < num_operations:
                op = operations[progress]
                send_tensor = parameters[op.send_shard_meta.name]
                tensor_sliced = slice_tensor(
                    send_tensor, op, True, slice_context=train_slice_context
                )
                if recv_rank == copy_rank:
                    copy_op_list.append(tensor_sliced)
                else:
                    if not use_batch_send_recv:
                        send_traj_list.append((op.send_shard_meta.name, recv_rank))
                    p2p_op_list.append(
                        dist.P2POp(
                            dist.isend,
                            tensor_sliced,
                            recv_rank,
                            group=weights_update_group,
                        )
                    )
                send_progress[recv_rank] = progress + 1
            else:
                finished_ranks.add(recv_rank)
        for rank in finished_ranks:
            unfinished_ranks.remove(rank)
```

这段循环每次从每个未完成的接收rank各取一个操作，轮流推进，直到所有rank的操作都取完。它有两个作用：一是让不同peer的操作交错提交，二是**让发送端构造P2POp的顺序与接收端一致**。接收端`nccl_build_recv_ops()`用同一套轮询逻辑遍历发送rank（[nccl_comm.py:447-487](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L447-L487)），因此`batch_isend_irecv()`里的send/recv天然配对，不需要额外协议。

`slice_tensor()`在发送端负责切片与缓存（[transfer_plan.py:690-728](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L690-L728)）：如果切片不连续（例如列切分），发送端会调用`.contiguous()`，并把结果缓存在`train_slice_context`里，key是`参数名-slices`；当同一个训练分片要发给多个推理实例时，这个缓存避免重复分配。接收端的`slice_tensor(..., is_train=False)`只返回view，不在这里做连续性处理；非连续的处理放在`nccl_build_recv_ops()`（见§3.4）。

操作构造完成后，`batch_send_recv()`负责执行（[nccl_comm.py:543-623](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L543-L623)）。默认走`use_group=True`的路径：

```python
    # Grouped execution path using batch_isend_irecv.
    if use_group:
        all_ops = _interleave_p2p_ops_by_peer(send_ops + recv_ops)
        works = dist.batch_isend_irecv(all_ops)
        if not blocking:
            return works
        for work in works:
            work.wait()
        device_util.synchronize()
        return []
```

`_interleave_p2p_ops_by_peer()`再按peer轮询交错一次（[nccl_comm.py:490-520](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L490-L520)），目的是让不同peer的操作交替进入NCCL。`use_group=False`时则按peer分配CUDA stream，最多64条（`NUM_COMM_STREAMS = 64`，[nccl_comm.py:34-38](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L34-L38)），每个peer固定用一条stream，保持peer内顺序、允许peer间并发（[nccl_comm.py:585-623](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L585-L623)）。**整个权重传输用的都是P2P send/recv，没有broadcast或all-gather；** 唯一发生在训练侧的`all_gather`是QKV格式转换里的TP组内重建（§3.5），它属于训练组，不属于权重交换组。

### 3.4 原地更新：recv-into-view

推理端在worker初始化时建立"HF参数名 → live参数"的字典（[weights_reader.py:727-732](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L727-L732)）：

```python
    def initialize(self):
        self.parameters = {
            hf_name: hf_param
            for name, param in self.model.named_parameters()
            for hf_name, hf_param in self.weight_converter.convert_param(name, param)
        }
```

这里的`hf_param`就是推理模型里`named_parameters()`拿到的对象，不是副本。`NCCLWorkerWeightsReader._update_weights()`每次更新时先构recv ops，再执行`batch_send_recv()`，最后回写非连续切片（[nccl_reader.py:339-408](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L339-L408)）。构造recv ops的核心几行在[nccl_comm.py:464-481](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L464-L481)：

```python
            if progress < num_operations:
                op = operations[progress]
                recv_tensor = parameters[op.recv_shard_meta.name]
                tensor_sliced = slice_tensor(recv_tensor, op, False)
                if not tensor_sliced.is_contiguous() and use_batch_send_recv:
                    original_tensor = tensor_sliced
                    tensor_sliced = tensor_sliced.contiguous()
                    non_contiguous_tensor_pairs.append((original_tensor, tensor_sliced))
                if not use_batch_send_recv:
                    recv_traj_list.append((op.recv_shard_meta.name, send_rank))
                p2p_op_list.append(
                    dist.P2POp(
                        dist.irecv,
                        tensor_sliced,
                        send_rank,
                        group=weights_update_group,
                    )
                )
```

如果`tensor_sliced`连续，它就是一个指向live参数底层存储的view，`irecv`直接写入；如果不连续，先把view`.contiguous()`成临时buffer，记录`(original_tensor, buffer)`，通信结束后由`_sync_non_contiguous_tensor_pairs()`做`copy_`回写（[nccl_reader.py:329-337](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L329-L337)）：

```python
        with torch.no_grad():
            for original_tensor, recv_tensor in non_contiguous_tensor_pairs:
                original_tensor.copy_(recv_tensor)
            non_contiguous_tensor_pairs.clear()
            del non_contiguous_tensor_pairs
```

连续与否由切片方向决定。对于row-major的二维权重：

| 参数类型 | 典型分片维 | 接收端切片 | 是否连续 | 路径 |
| --- | --- | --- | --- | --- |
| `q_proj`/`gate_proj`等 | 0（行切） | `tensor[start:end, :]` | 是 | `irecv`直接写入view，零临时buffer |
| `o_proj`/`down_proj`等 | 1（列切） | `tensor[:, start:end]` | 否 | 临时contiguous buffer + `copy_`回写 |
| LayerNorm等 | 不分片 | 完整张量 | 是 | 直接写入 |

<div align="center">
  <img src="./pics/recv-into-view-memory.svg" alt="Awex推理端recv-into-view显存布局对比：dim-0行切连续直写与dim-1列切临时contiguous buffer回写" width="100%">
</div>

**图3-1：推理端recv-into-view的HBM物理布局对比（行切连续直写 vs 列切临时buffer回写）。**

所以"原地更新"的准确说法是：**接收目标始终是推理模型已有的参数存储；连续切片做到零额外分配，非连续切片需要一块等同于目标slice的临时buffer。** 这块临时buffer在`_sync_non_contiguous_tensor_pairs()`完成后即释放。实际参数里有多少走buffer路径，取决于分片维映射：`o_proj`与`down_proj`这类列切参数在一个Transformer层里占相当比例，所以整个权重更新并非"零临时显存"，它省掉的是为整套模型参数再分配一份完整副本。

更新完成后，worker会调用`scheduler.flush_cache()`并断言成功（[weights_reader.py:752-767](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L752-L767)）。旧权重生成的KV cache对新权重无效，这一步是正确性要求，不是可选优化。整个更新还会在权重交换组上做一次`dist.barrier`（[nccl_reader.py:398-400](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L398-L400)、[nccl_writer.py:283-286](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L283-L286)），然后各自清理临时张量。

### 3.5 格式转换：训练侧一次性把数据变成推理端要的形状

如果命名与布局不一致，传输计划再准也没有意义。Awex选择让**HuggingFace命名空间作为两侧的中间语言**，并且把布局变换放在训练端发送之前（[mcore_converter.py:689-736](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L689-L736)）。训练侧`McoreToHFWeightConverter.convert_param()`的入口逻辑大致是：

```python
    @torch.no_grad()
    def convert_param(
        self, name: str, parameter: torch.Tensor, vp_stage: int = None
    ) -> List[Tuple[str, torch.Tensor]]:
        name = name.replace("module.", "")
        name = _process_mcore_pp_name(
            name,
            self.rank_info,
            self.hf_config,
            self.tf_config,
            vp_stage=vp_stage,
            pp_stage_layer_id_map=self._pp_stage_layer_id_map,
        )
        direct_name_mapping = {
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            "decoder.final_layernorm.weight": "model.norm.weight",
        }
        if name in direct_name_mapping:
            return [(direct_name_mapping[name], parameter)]
        if "output_layer.weight" in name:
            return self._convert_lm_head_param(name, parameter)
        name = name.replace("decoder.layers.", "")
        layer_number, remaining_name = name.split(".", 1)
        if "self_attention" in remaining_name:
            converted = []
            for attn_name, param in self._convert_attention_param(
                remaining_name, parameter, layer_number
            ):
                attn_name = self._normalize_attn_name(attn_name)
                converted.append((f"model.layers.{layer_number}.{attn_name}", param))
            return converted
        elif "mlp" in remaining_name:
            ...
        else:
            raise NotImplementedError(f"Unsupported parameter name: {name}")
```

它做四件事：去`module.`前缀、把PP local层号换成全局层号、把直接映射的名字换成HF名、按`self_attention`/`mlp`把参数分发给子转换器。返回值是`List[Tuple[str, Tensor]]`，不是一个名称对一个张量：一个Megatron参数可以拆成多个HF参数，例如默认情况下`linear_fc1`会被拆成`gate_proj`与`up_proj`；此外，注意力子转换器还会经`_normalize_attn_name()`（[mcore_converter.py:675-687](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L675-L687)）将`self_attn.qkv_proj`统一改为`attention.query_key_value_proj`，与§2.1里的参数命名对齐。**这种"一对多"的返回形态，是后续元数据与计划能按HF参数粒度对齐的前提。**

QKV是转换里最复杂的一段。`transform_mcore_qkv_weight()`先对训练TP组做`get_full_tensor()`（内部`dist.all_gather`，[mcore_converter.py:937-949](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L937-L949)），再根据`weight.shape[0]`匹配三种格式（replicated、compact GQA、Qwen3 GQA）并解包返回`(all_query, all_key, all_value)`，三种都不匹配就抛`ValueError`（[mcore_converter.py:952-1068](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L952-L1068)）。compact GQA是主流路径，核心是按KV group切块再拆Q/K/V（[mcore_converter.py:1027-1040](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L1027-L1040)）：

```python
    elif actual_size == expected_compact_size:
        # Compact GQA format: K and V have reduced size
        query_list = []
        key_list = []
        value_list = []
        for qkv in torch.chunk(weight, total_num_kv_heads, dim=0):
            q, k, v = qkv.split([each_query_size, each_kv_size, each_kv_size], dim=0)
            query_list.append(q)
            key_list.append(k)
            value_list.append(v)
        # concat the query, key, value
        all_query = torch.cat(query_list, dim=0)
        all_key = torch.cat(key_list, dim=0)
        all_value = torch.cat(value_list, dim=0)
```

解开QKV后，由调用方`convert_qkv_weight_along_tp_attention()`（[mcore_converter.py:1071-1121](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L1071-L1121)）按**推理侧的TP大小**重切分并重排成`merged`，最后在`train_tp_size > 1`时按`train_tp_size`切回当前训练rank对应的片段`shards[train_tp_rank]`；异构TP下（如TP=4到TP=2）每个训练rank只持有目标推理分片的一部分，发送与接收分片的对齐仍由传输计划的超矩形交集完成：

```python
    query_shards = query.chunk(infer_atten_tp_size, dim=0)
    if infer_atten_tp_size >= total_num_kv_heads:
        num_kv_head_replicas = divide(infer_atten_tp_size, total_num_kv_heads)
        key_chunks = key.chunk(total_num_kv_heads, dim=0)
        key_shards = [k for k in key_chunks for _ in range(num_kv_head_replicas)]
        value_chunks = value.chunk(total_num_kv_heads, dim=0)
        value_shards = [v for v in value_chunks for _ in range(num_kv_head_replicas)]
    else:
        key_shards = key.chunk(infer_atten_tp_size, dim=0)
        value_shards = value.chunk(infer_atten_tp_size, dim=0)
    qkv_tp_groups = []
    for query_shard, key_shard, value_shard in zip(
        query_shards, key_shards, value_shards
    ):
        qkv_tp_groups.append(query_shard)
        qkv_tp_groups.append(key_shard)
        qkv_tp_groups.append(value_shard)
    merged = torch.cat(qkv_tp_groups, dim=0)
    if train_tp_size and train_tp_size > 1:
        ...
        shards = torch.chunk(merged, train_tp_size, dim=0)
        return shards[train_tp_rank]
    return merged
```

这段逻辑的代价是显式的：**每次权重更新、每个注意力层，`convert_qkv_weight_along_tp_attention()`都会调用`transform_mcore_qkv_weight()`在训练TP组内执行一次`all_gather`重建完整QKV，再按推理TP重排并切回当前训练rank**。对于32层、TP=4的模型，这就是每层一次集合通信，位于同步的关键路径上。Awex的取舍是"用训练侧的一次重排与all_gather，换推理侧不需要做格式转换与集合通信"；这个取舍在训练TP与推理TP不同的时候尤其划算，但也是我阅读时认为最值得继续优化的地方：如果推理TP不大于训练TP，理论上可以直接发送训练侧的QKV分片，由推理端本地做布局重排，省掉这次all_gather。源码尚未实现这条优化，实际收益取决于TP拓扑与模型层数。

MLP侧的转换相对轻。默认行为是将`linear_fc1`拆成`gate_proj`与`up_proj`：`_fuse_qkv()`默认返回`True`（[mcore_converter.py:658-660](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L658-L660)），而`_fuse_gate_up_proj()`默认返回`False`（[mcore_converter.py:662-663](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L662-L663)），因此`linear_fc1`会经`narrow()`拆成零拷贝的`gate_proj`与`up_proj`两个view（[mcore_converter.py:534-550](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L534-L550)），`linear_fc2`直接映射为`down_proj`。如果某个子类把`_fuse_qkv()`改成`False`，当前的非fused分支用`shape0 // 3`来切Q/K/V（[mcore_converter.py:486-497](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L486-L497)），对Q/K/V宽度不等的GQA模型会切错；基线默认实现不会进入这条分支，属于自定义子类时需要注意的边界。

还有两个边界值得记下。`_convert_lm_head_param()`在`hf_config.norm_head`为真时对`parameter`做`F.normalize(dim=0)`（[mcore_converter.py:665-672](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L665-L672)）；当TP>1时，这里的`parameter`只是完整权重在dim0上的本地切片，对切片做L2归一化与先全量归一化再切片在数学上不等价，这一路径尚未做数值实验验证。另一个边界是fused/non-fused的格式判定完全依赖QKV总行数，`expected_compact_size`、`expected_replicated_size`、`expected_qwen3_gqa_size`三者若发生碰撞，形状匹配可能命中错误分支，需要模型级测试覆盖。

转换发生在哪里？训练端`NCCLWeightsWriter`从传输计划收集`required_param_names`（[nccl_writer.py:79-84](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L79-L84)），在每个step只转换计划真正会用到的参数（[nccl_writer.py:225-237](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L225-L237)）；`convert_parameters()`遍历模型（Megatron VPP时是多个module）、按`required`过滤后再放入字典（[weights_writer.py:237-274](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L237-L274)）。推理侧的`SGlangToHFWeightConverter`/`VLLMToHFWeightConverter`只用于建立本地参数名到HF名的映射，数据本身仍指向已有张量（[sglang_converter.py:116-186](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/sglang_converter.py#L116-L186)、[vllm_converter.py:31-56](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/vllm_converter.py#L31-L56)）。**所以"格式转换"主要发生在训练端；推理端在初始化时用converter把本地张量对到HF名字，之后只做recv与copy。**

### 3.6 Unified Weight Adaptation Layer的定位

Awex的README把"Unified Weight Adaptation Layer"列在核心特性里，说它自动处理跨并行策略与引擎框架的张量格式/布局差异（[README.md:12-24](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/README.md#L12-L24)）。读完源码，我的理解是：**它不是某一个模块或基类，而是converter、sharding strategy、meta resolver、model registry与transfer plan共同构成的一条"把训练/推理映射到统一坐标"的适配层。** 它统一了四件事：

| 被统一的东西 | 实现位置 | 对外稳定的契约 |
| --- | --- | --- |
| 参数命名与张量布局 | `McoreToHFWeightConverter`、`SGlangToHFWeightConverter`、`VLLMToHFWeightConverter` | 双方都用HF命名空间匹配；训练端产出推理端期望的布局 |
| 分片语义与全局坐标 | `ShardingStrategy`、`ParameterMeta`/`ParameterShardMeta`、`ParamMetaResolver` | 每个分片有全局shape、`global_offset`、分片维与副本信息 |
| 模型差异化 | `ModelRegistry` + `awex/models/*.py`的`CONFIG` | 标准Transformer零配置走默认；特殊模型注册自定义sharding/converter（[registry.py:69-102](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/models/registry.py#L69-L102)） |
| 传输方向与目标rank | `TransferPlanBuilder` | 发送端/接收端各自独立构建、顺序确定、按`global_transfer_rank`过滤 |

以下职责位于适配层之外：

- **训练与推理引擎本身**：训练侧目前只接入Megatron-Core（`get_train_weights_converter`在engine_name不是`mcore`时直接`NotImplementedError`，[registry.py:124-148](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/models/registry.py#L124-L148)）；推理侧有SGLang/vLLM适配。
- **通信后端**：converter与元数据不感知NCCL/HCCL/file/AState，`get_weights_exchange_reader/writer()`按`comm_backend`选实现（[weights_reader.py:812-815](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L812-L815)、[weights_writer.py:509-523](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L509-L523)）。
- **运行时控制**：PP调度、KV cache刷新、内存占用释放、EPLB重平衡都不在这层；EPLB后的计划重建在源码里仍是TODO（[weights_reader.py:260-261](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L260-L261)）。
- **模型结构本身**：converter依赖参数命名约定，`ShardingStrategy`依赖名称匹配，二者都不理解任意新架构；`ModelRegistry`的默认回退只是把标准Transformer的假设套上去（[registry.py:49-58](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/models/registry.py#L49-L58)）。

把这条边界说清楚，才能理解为什么Awex既强调"支持任意模型架构"，又在源码里保留了一堆名称匹配与模型特例：**适配层解决的是"怎么把两边的描述放到同一个坐标系"，不是"自动理解任意模型架构"。** 新模型只要参数名与布局遵循已有约定，就能零配置工作；否则需要在`awex/models/`下提供`CONFIG`，或者扩展`ShardingStrategy`/converter。

## 4. 主路径与边界条件

### 4.1 一次权重更新的主路径

把上面的五段串起来，一次`write_weights(step_id)`与`update_weights(step_id)`的完整链路及联合进程组rank拓扑如图4-1所示。

<div align="center">
  <img src="./pics/rank-transfer-topology.svg" alt="Awex联合进程组rank拓扑与每步权重交换链路（MetaServer初始化、训练侧QKV重排、P2P轮询传输与flush_cache）" width="100%">
</div>

**图4-1：联合进程组rank拓扑与初始化/每步权重交换主路径（非colocate、NCCL/HCCL后端）。**

按代码顺序拆开，主路径是：

1. **初始化训练侧**：`write_weights()`发现还没初始化，就调用`_initialize()`（[weights_writer.py:303-309](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L303-L309)）。父类`_initialize()`读取`infer_conf`、构建训练元数据、发布、取推理元数据、检查键匹配（[weights_writer.py:143-235](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L143-L235)）；`NCCLWeightsWriter._initialize()`再构建局部传输计划、取`required_param_names`、从MetaServer取`master_info`、建立权重交换组并握手（[nccl_writer.py:49-122](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L49-L122)）。
2. **初始化推理侧**：控制进程`WeightsReader.update_weights()`懒初始化时先收集推理元数据、发布、取训练元数据，再把任务注到TP worker；每个worker创建`NCCLWorkerWeightsReader`并初始化：构建传输计划、由rank 0发布`master_info`、建立权重交换组、与writer握手（[weights_reader.py:301-323](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L301-L323)、[weights_reader.py:172-243](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L172-L243)、[nccl_reader.py:60-134](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L60-L134)）。
3. **每个step的训练侧**：`convert_parameters(required_names)`只转换计划需要的参数；`nccl_build_send_ops()`轮询构造send ops；`batch_send_recv()`提交；`dist.barrier`；`finally`里清空`p2p_op_list`与`parameters`并`gc.collect()`（[nccl_writer.py:220-304](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L220-L304)）。
4. **每个step的推理侧**：worker的`update_weights()`调用`_update_weights()`；后者建recv ops、执行`batch_send_recv`、回写非连续切片、barrier、清理（[weights_reader.py:752-767](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L752-L767)、[nccl_reader.py:339-408](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L339-L408)）；`update_weights()`随后`flush_cache()`。
5. **可选校验**：若`weights_validation_steps > 0`，控制进程会走`_validate_weights()`；传输之后，推理侧的worker会把通信写入后的参数与从文件加载到`scheduler._asystem_copied_parameters`的权重逐参数比较（`exact_match=True`），并检查NaN（[weights_writer.py:420-500](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L420-L500)、[weights_reader.py:457-507](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L457-L507)、[weights_reader.py:510-572](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L510-L572)）。这条路径默认关闭，不属于主路径。

### 4.2 边界条件与坑点

下面这些是我在源码里确认过、或者认为需要明确标出的边界；它们不全都属于"主路径"，但都会影响读者对"零冗余 + 原地更新"这句话的理解。

| 条件 | 源码行为 | 影响与判断 |
| --- | --- | --- |
| `comm_backend`选择 | `InferenceConfig`默认`"file"`（[config.py:66-67](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/config.py#L66-L67)）；train engine侧若未提供属性，writer回退`"nccl"`（[weights_writer.py:97](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L97)）；Quick Start显式写`comm_backend="nccl"`（[README.md:124](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/README.md#L124)） | 本文主路径需要显式选NCCL/HCCL；默认配置更接近文件后端。不要把"Awex默认走NCCL"当事实 |
| TP非整数倍关系 | 交集算法对任意整数区间成立，源码未见对`train_tp`与`infer_tp`整数倍关系的校验 | 能算出结果，但一个训练分片会被拆给多个推理rank（或反之），op数量上升；生产是否允许需自行验证 |
| PP两侧都存在 | 训练侧层号全局化、计划按全局名字匹配；`CommunicationOperation`里预留了`pp_rank`字段但builder未赋值（[transfer_plan.py:51-56](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/transfer_plan.py#L51-L56)） | 元数据层能处理PP；仓库测试只覆盖PP名称映射，没有PP端到端传输测试，不能据此宣称PP>1已验证 |
| EP/ETP | `ShardingType`有`EP_SHARDING`与`EP_TP_SHARDING`（[param_sharding.py:26-35](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L26-L35)）；`get_full_tensor`有`# TODO: support ep_tp`（[mcore_converter.py:937-947](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L937-L947)） | EP/ETP元数据能表达，但QKV转换的TP all-gather未支持EP-TP组合；不要把完整MoE EP路径当成已验证 |
| 权重绑定（tied embeddings） | 训练侧在PP最后一个stage把`lm_head.weight`别名到`model.embed_tokens.weight`（[weights_writer.py:255-262](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/weights_writer.py#L255-L262)）；推理侧对vLLM补alias（[weights_reader.py:734-747](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L734-L747)） | 有专门处理；若两侧tie策略不一致，名称匹配可能失败 |
| 非连续切片的临时buffer | 仅当`use_batch_send_recv=True`且切片非连续时分配（[nccl_comm.py:468-471](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/transfer/nccl_comm.py#L468-L471)）；`use_batch_send_recv=False`走`_send_recv_one_by_one()`，那里会临时contiguous并回写（[nccl_reader.py:410-440](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L410-L440)） | "原地"不等于"零临时显存"；列切参数会分配临时buffer |
| `use_batch_send_recv`开关 | 由环境变量`AWEX_USE_BATCH_SEND_RECV`控制，默认`"1"`（[weights_reader.py:717-720](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L717-L720)） | 关掉后走逐op路径；源码注释说这是给调试或部分硬件（如910B）用的备选路径 |
| `_send_recv_one_by_one`的兼容性 | 调用`op_dist.op(tensor, group=..., tag=op_dist.tag, group_src/group_dst=op_dist.group_peer)`（[nccl_reader.py:423-428](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L423-L428)、[nccl_writer.py:313-318](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L313-L318)） | 当前环境PyTorch 2.10的`P2POp`与`irecv/isend`已支持`tag`/`group_peer`/`group_src`；该路径是否兼容旧版PyTorch尚未实测 |
| 进程组销毁 | `destroy_pg_after_update`由`AWEX_DESTROY_PG_AFTER_UPDATE`控制，默认`"0"`；真正销毁只在`backend == "hccl"`时发生（[weights_reader.py:717-719](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L717-L719)、[nccl_reader.py:223-229](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/nccl_reader.py#L223-L229)、[nccl_writer.py:173-179](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L173-L179)） | 仅在`backend == "hccl"`且显式开启时每步销毁PG |
| EPLB重平衡 | `# TODO(mubai) EPLB: needs to rebuild weights meta if robust experts rebalance.`（[weights_reader.py:260-261](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L260-L261)） | 专家重平衡后计划不会自动重建；当前实现没有闭环 |
| dtype一致性 | 元数据保存`dtype`并转换为`torch.dtype`，但计划/recv构造里未见两端dtype相等的显式校验；NCCL不做类型检查 | 若训练与推理dtype不一致，存在静默写错数据的风险；当前未做运行验证 |
| colocate模式 | `NCCLWeightsWriter._init_writer_in_colocate_mode()`引用`self.asystem_train_config`（[nccl_writer.py:181-184](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L181-L184)），全仓检索只有这一处引用、没有任何赋值 | colocate路径在源码层面会先触发`AttributeError`；当前未运行验证，属于高风险未覆盖路径 |
| MetaServer | 进程内KV、aiohttp、`client_max_size=2GB`（[meta_server.py:45-53](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_server.py#L45-L53)）；单点服务，无副本/持久化；客户端轮询等待（[meta_server.py:552-582](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/meta/meta_server.py#L552-L582)） | 初始化与colocate协调依赖它；MetaServer故障会阻塞初始化；这是结构性单点 |
| RDMA/共享内存 | README宣称支持NCCL、RDMA与共享内存（[README.md:20-21](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/README.md#L20-L21)）；但在本commit的`awex/`目录检索`rdma`无代码命中 | 正文覆盖NCCL/HCCL与colocate IPC代码路径；README中的RDMA性能数字属于作者报告 |

### 4.3 性能数字的口径

README给出了一张作者报告表：10B/31GB模型，verl 3.5S、Awex NCCL 0.8S、RDMA 0.5S；1T/1000GB（FP8）模型，Awex NCCL 20S、RDMA 6S（[README.md:52-60](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/README.md#L52-L60)）。这些数字属于上游作者报告，并非本地实测结果。按源码推导，能够确定的结论是结构性的：每个参数字节在传输计划里只被覆盖一次，QKV转换会在训练TP组内做`all_gather`，非连续切片需要临时buffer，每步包含一次全局barrier与一次KV cache flush；这些机制与具体秒数之间仍隔着硬件、拓扑、模型结构与NCCL版本。

## 5. 验证范围与未覆盖路径

- **已运行的本地CPU验证**：在本地执行`test_transfer_plan_cpu_sim.py`获得`3 passed`（1D分片CPU模拟，未使用GPU与NCCL）；`test_meta_resolver.py`（18个）、`test_transfer_plan.py`（31个）与`test_transfer_plan_cpu_sim.py`（3个）三文件合集在`pytest --collect-only`下共收集到52个测试（`test_mcore_pp_mapping.py`在当前本地Megatron-LM环境下触发导入报错，未纳入通过集合）。
- **源码自身的维护风险与文档偏差**：
  - `param_sharding.py`中`get_expert_sharding_strategy()`直接返回字典中的`sharding_dim`（`experts.w13_weight`为0、`experts.w2_weight`为1），而同文件docstring示例写的是1与2（[param_sharding.py:63-64](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L63-L64)、[param_sharding.py:86-89](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L86-L89)、[param_sharding.py:214-229](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/sharding/param_sharding.py#L214-L229)）；
  - `NCCLWeightsWriter._init_writer_in_colocate_mode()`引用了全仓未赋值的`self.asystem_train_config`（[nccl_writer.py:181-184](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/writer/nccl_writer.py#L181-L184)）；
  - EPLB重平衡后的计划重建（[weights_reader.py:260-261](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/reader/weights_reader.py#L260-L261)）与`get_full_tensor()`的`ep_tp`支持（[mcore_converter.py:940](https://github.com/inclusionAI/asystem-awex/blob/45a917b01eacbdd1074ef1ab009866b838d94837/awex/converter/mcore_converter.py#L940)）在源码中仍标记为`TODO`。
- **未覆盖的运行路径与版本口径**：
  - 未运行多GPU/NCCL端到端测试（`weights_exchange_it.py`、`weights_exchange_vllm_it.py`、`test_weights_writer.py`），也未运行多节点、PP>1×推理PP>1、EP/ETP、EPLB重平衡、colocate模式、`norm_head=True`且TP>1的数值实验、`dtype`不一致实测、旧版PyTorch上的`_send_recv_one_by_one`、以及`DualPipeV`/`flush_cache`/`MetaServer`高并发扩展性验证；
  - 未复现README中的性能数字，也未实测QKV `all_gather`的延迟占比；
  - 上述源码核验固定于`inclusionAI/asystem-awex`的commit `45a917b01eacbdd1074ef1ab009866b838d94837`；若需关注`v0.8`至`v0.9`新增的Mooncake后端与Qwen3/3.5/3.6 converter，应另行核对新commit。

> 如果只带走一句话：**Awex的零冗余不是一个通信开关，而是一套以"全局坐标 + 交集计划 + recv-into-view"为核心的跨框架适配管线；它的收益来自每个目标字节只搬一次，它的代价则落在训练侧格式转换、非连续切片的临时buffer、以及一套要求两侧模型/命名/分片描述严格对齐的元数据契约上。**

最后感谢inclusionAI团队开源asystem-awex，让跨引擎权重交换的元数据、交集计划与原地写入细节可以直接对照源码逐段拆清。

# Vime源码走读：Agent适配层、双引擎后端与Ray编排的状态边界

我最近在对照slime和vime这两套血缘很近的框架（vime的README写明它"built on slime""derived from slime"，见[README.md:7](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/README.md#L7)和[README.md:89](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/README.md#L89)），越读越觉得"Agent RL框架"这个词把最难的部分藏起来了。在普通RLHF里，rollout就是一个prompt进去、一段response出来；到了agentic RL，rollout变成外部agent runtime驱动的一串HTTP请求：多轮、工具调用、上下文拼接、可能中途压缩或分叉出多条训练样本。与此同时，训练侧仍是Megatron的TP/PP/CP/EP并行和分布式optimizer，推理侧是vLLM自己的TP/DP、PagedAttention、KV cache与CUDA Graph。两条链各有自己的并行布局、权重格式和显存生命周期，中间只靠几处数据交接连起来。

所以我想弄清楚的是：**这些状态分别由哪个模块持有、在哪个边界上交接、交接时代价记在谁头上，以及哪些能力是vime自己实现的、哪些其实是委托给上游的**。已经发布的[rlhf/async-rl-training-landscape/readme.md](../async-rl-training-landscape/readme.md)在异步训练、准入、权重与一致性等维度上横向比较过16个框架，其中也覆盖了vime；本篇沿vime自己的模块做一次源码级架构走读，把它的状态所有权与交界拆开看。

路线图如下：

1. 先建立四类状态与三条交界的框架：Agent协议、rollout调度、训练侧、推理侧。
2. 从Ray编排与主循环进入，看GPU如何分配、训练与推理如何轮流占卡、数据如何从Sample变成每个DP rank的Box。
3. 沿rollout入口与奖励、Agent适配层两条路径，看轨迹如何在API边界被截获、如何变成训练样本。
4. 看Megatron训练后端、权重同步、vLLM后端与插件工具各自持有什么、委托了什么，最后用生命周期表结算成本。

感谢vime社区把这样一套完整的agentic RL栈开源出来。

## 1. 四类状态与三条交界

在vime里，一次"生成-训练-回传"循环涉及四类彼此独立的状态，而不是所有模块共享同一份内存状态：

- **Agent协议状态**：每个agent会话的HTTP请求历史、system prompt哈希、tools schema、已处理消息、逐轮`TurnRecord`（prompt token、输出token、logprob）、以及从轨迹拼出的`TokenSegment`。它存在于`vime/agent/`的HTTP适配器进程里，生命周期以一次会话为单位。
- **Rollout与数据调度状态**：`DataSource`里的样本队列、`RolloutManager`管理的vLLM引擎、每个rollout的`GenerateState`（tokenizer、并发信号量、采样参数、DP均衡计数）、过滤与指标，以及把Sample列表转成训练张量后的DP切分与micro-batch调度。它由`vime/ray/rollout.py`和`vime/rollout/`持有，生命周期跨越一次或多次rollout。
- **训练状态**：Megatron模型分片、optimizer、学习率调度器、并行进程组、`TensorBackuper`里按tag保存的CPU权重备份、以及当前激活的模型tag（actor/ref/teacher/old_actor）。它由`MegatronTrainRayActor`持有，生命周期是训练全程。
- **推理状态**：vLLM子进程、weights/kv_cache/cuda_graph三类显存、router注册信息、`weight_version`、以及每个引擎的拓扑（TP/PP/DP、多节点）。它由`VLLMEngine`与`RolloutServer`持有，生命周期是推理服务全程。

**三条交界**把这些状态串起来：第一条是**rollout到训练的数据契约**，把Sample、reward、loss mask、rollout logprob和rollout_id按DP切分并打包为每rank一个`Box`（`list[Box]`），训练侧按`dp_rank`解包为`RolloutBatch`消费；第二条是**训练到推理的权重契约**，把Megatron布局的参数转换成HF命名，经CUDA IPC或NCCL送到vLLM，并记录权重版本；第三条是**GPU驻留契约**，决定训练和推理是否colocate、何时sleep/wake、通信组何时销毁重建、训练权重备份如何复用。

把四类状态与三条交界画成一张图，就是本文后续要逐段核对的调用链与边界：

<div align="center">
  <img src="./pics/vime-architecture-boundaries.svg" alt="Vime四类状态所有权、三条交界与插件及离线工具边界架构图" width="100%">
</div>

这张图里没有一条边是"共享内存直接读"，所有交接都经由显式通信边界完成：Ray ObjectRef与remote元数据调用、HTTP请求，或CUDA IPC/NCCL传输。这也解释了为什么vime的很多状态必须显式备份或重建，而不能假设某个对象一直活着。

| 状态 | 持有模块 | 何时创建/改写 | 交接到哪 | 主要代价 |
| --- | --- | --- | --- | --- |
| 会话、TurnRecord、TokenSegment | `vime/agent` | 每次agent请求结束、会话关闭时 | `Sample`（可能fan-out成多条） | 在API层重建prompt token与loss mask；逐轮logprob |
| 奖励、loss_mask、rollout_id | `RolloutManager._convert_samples_to_train_data` | 每次rollout结束 | 按DP切分为`list[Box]`，训练侧按`dp_rank`解包为`RolloutBatch` | 一次全量奖励后处理；按rollout分组归约 |
| DP分区、micro-batch索引 | `build_dp_schedule` | 每次`generate`返回前 | 每个DP rank一个`Box` | 先pack再分发；PP对齐与trailing rollout裁剪 |
| 并行配置 | `MegatronTrainRayActor.train_parallel_config` | 训练Actor初始化后 | `RolloutManager` | 调度依赖Megatron实际dp/cp/vpp配置 |
| 模型与optimizer | Megatron | 训练全程 | checkpoint、权重同步 | 每step一次权重备份D2H；checkpoint落盘 |
| CPU权重备份（各tag） | `TensorBackuper` | 初始化、每step、ref更新、old_actor队列 | 权重同步的`weights_getter` | 每个tag一份本地权重，pinned CPU内存 |
| 推理权重/KV/CUDA Graph | vLLM subprocess | 启动、offload/onload、权重更新 | 无（推理自用） | 显存释放/恢复；每次权重更新刷prefix cache |
| 权重版本 | `WeightUpdater` / `VLLMEngine` | 每次`update_weights` | CI校验、路由请求 | 版本只做匹配校验，不解决并发准入 |

## 2. Ray编排与主循环：谁占哪些GPU，数据怎样落到rank

### 2.1 一个Placement Group里的训练与推理

`create_placement_groups`（[placement_group.py:80-109](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/placement_group.py#L80-L109)）先算总GPU数：非colocate是"训练GPU数+推理GPU数"，colocate则只算训练GPU数，推理的`rollout_offset=0`，与训练共享同一批bundle。`_create_placement_group`用`PACK`策略建group，再用一个只占1 GPU的`InfoActor`逐bundle问出"节点IP+物理GPU ID"，按IP和GPU编号排序，得到一个确定的逻辑rank→物理GPU映射（[placement_group.py:42-77](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/placement_group.py#L42-L77)）。这一步解决的是分布式训练里的老问题：Ray的bundle索引不保证与实际GPU对应，而TP/PP/CP的rank顺序需要可复现。

让colocate通过Ray调度器准入的是**分数GPU预约**。`allocate_train_group`给每个训练Actor请求`num_gpus_per_actor=0.4`（[placement_group.py:112-120](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/placement_group.py#L112-L120)），`ServerGroup.start_engines`给每个vLLM引擎Actor请求`num_gpus=0.2`、`num_cpus=0.2`（[rollout.py:105-133](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L105-L133)）。这些数字是Ray的调度记账，不是实际GPU用量；它们让训练Actor和推理引擎Actor能被调度到同一个bundle上、共享同一张物理卡，而vLLM真正的GPU占用由子进程和`--rollout-num-gpus-per-engine`决定。colocate模式下`arguments.py`默认把`offload_train`和`offload_rollout`都设为True（[arguments.py:1762-1791](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/arguments.py#L1762-L1791)），并强制`rollout_num_gpus`等于训练GPU数；训练和推理不是靠分卡隔离，而是靠时间上的offload/onload切换。

哪些推理组需要参与offload由启动逻辑算出来：`needs_offload = args.offload_rollout and group_abs_start < megatron_num_gpus`（[rollout.py:1069-1076](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L1069-L1076)）。与训练GPU重叠的组才走vLLM的sleep/wake；不重叠的组在overrides里把`enable_memory_saver`关掉，避免无意义地消耗CPU备份内存。这个判断把"哪些推理显存需要为训练让路"做成了配置层的结果，而不是到处写`if colocate`。

### 2.2 训练循环与并行配置的回传

同步训练的主循环在`train.py`（[train.py:67-99](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/train.py#L67-L99)）：`generate`→（可选）`offload_rollout`→`async_train`→周期性`save_model`→`offload_train`/`clear_memory`→`onload_weights`→`update_weights`→`onload_kv`→（可选）`eval`。和slime早期版本不同，vime的训练Actor自己会在`train()`里wake_up、结束时sleep（[actor.py:383-403](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L383-L403)），所以外层的`offload_train`在启用offload时只做`clear_memory`，不负责把模型搬走。

`train_async.py`把"下一步rollout"提前发出：先`generate(start_rollout_id)`拿到future，每轮训练前同步上一轮future、再提前发下一轮（[train_async.py:35-43](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/train_async.py#L35-L43)）。权重更新受`update_weights_interval`控制，更新前必须先把正在跑的下一轮rollout同步完，避免"生成到一半权重被换掉"（[train_async.py:69-73](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/train_async.py#L69-L73)）。代码明确`assert not args.colocate`，异步模式不支持colocate；这说明"流水线重叠"和"同卡时分复用"在vime里是互斥的两种运行形态。

<div align="center">
  <img src="./pics/vime-colocate-timeline.svg" alt="Vime同步Colocate时分复用与异步Disaggregated流水线重叠双形态时序对比图" width="100%">
</div>

训练Actor初始化完成后，会把自己的`train_parallel_config`（含`dp_size`、`cp_size`、`vpp_size`、`microbatch_group_size_per_vp_stage`）通过`set_rollout_manager`推给`RolloutManager`（[train_actor.py:121-124](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/train_actor.py#L121-L124)、[actor.py:92-97](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L92-L97)）。也就是说，**rollout侧虽然先于训练侧初始化，但数据切分规则要等训练侧把Megatron并行参数告诉它之后才能定**。这就是状态边界的一个典型例子：调度逻辑在RolloutManager手里，调度参数却由训练后端定义，二者通过一次remote调用对齐。

### 2.3 数据如何从Sample变成每个DP rank的Box

`RolloutManager.generate`（[rollout.py:482-495](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L482-L495)）的返回值在文档里被写成`RolloutBatch`，但看代码它返回的是`self._split_train_data_by_dp(data)`，也就是**每个DP rank一个`Box(ray.put(rollout_data))`的列表**。这个区别很重要：vime不是把所有样本放进一个dict让训练侧自己切，而是在rollout侧就完成了"按rollout分组→打包micro-batch→按DP rank分区"的调度，训练侧只按`dp_rank`取自己那个Box。

调度器`build_dp_schedule`（[dp_schedule.py:66-191](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/dp_schedule.py#L66-L191)）的模块注释把策略总结为"pack first, distribute second"：

1. 先按`rollout_id`把样本分组，每`global_batch_size`个rollout切成一个训练步；尾部不够一个step的rollout会被丢弃。
2. 每步内做一次first-fit装箱（动态batch）或固定`micro_batch_size`切块（静态batch）；动态路径下每个bin的token上限是`max_tokens_per_gpu * cp_size`，单个超长样本会单独成bin。
3. 把micro-batch数补到`dp_size * (mb_group if vpp>1 else 1)`的倍数：VPP要求每个rank的micro-batch数是`microbatch_group_size_per_vp_stage`的倍数，而所有DP rank的micro-batch数必须相同，否则PP同步会挂。
4. 把`K`个micro-batch分给`dp_size`个rank，每个rank`K/dp_size`个；开`balance_data`时对micro-batch的token总和使用Karmarkar-Karp均衡，否则按跨步轮转。

这段调度代码对几个不变量做了断言和注释：每个DP rank每步的`num_microbatches`相同；动态路径下每个mbs不超过`max_tokens_per_gpu * cp_size`（超长单样本除外）；所有保留的样本恰好被放一次；展平一个rank的`micro_batch_indices`应覆盖它的全部样本。它们不是装饰性注释，而是训练侧`DataIterator`能安全按索引取batch的前提。

`_convert_samples_to_train_data`（[rollout.py:649-744](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L649-L744)）负责数据契约的另一半。它把`Sample.tokens`（完整prompt+response）、`response_length`、`rewards`、`raw_reward`、`truncated`、`rollout_ids`、`loss_masks`等收集成训练dict，并做两件容易被忽略的事：一是**对`loss_mask`做长度断言**（必须等于`response_length`，否则无法对齐response-only的loss归约），二是**预计算`rollout_mask_sums`**：把同一条rollout的所有sibling样本的mask总和广播到每个样本上，供训练侧的`get_sum_of_sample_mean`做per-rollout分母。这个设计是为了解决"一条agent轨迹被fan-out成多个训练样本，又被first-fit拆到不同micro-batch"时，per-sample mean分母被切碎的问题；如果各segment仍以自身的`loss_mask.sum()`做分母，拆分后的多段样本就会各自按完整权重进入batch均值，拉高该条轨迹的相对权重。

拿到每个rank的`Box`后，训练Actor的`_get_rollout_data`（[actor.py:201-280](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L201-L280)）调`process_rollout_data`（[utils/data.py:285-296](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/data.py#L285-L296)）取出对应rank的Box，再把tokens/loss_masks搬到GPU、对rollout_log_probs等做CP切片；`Box`的解包和`partition`重排决定了每个rank看到的是自己那些样本，`raw_reward`和`total_lengths`则保留全量、留给训练侧再切。这里体现的边界是：**rollout侧决定"谁处理哪些样本、怎么分成micro-batch"，训练侧决定"怎么把样本切成CP chunk、怎么按CP/reduce计算loss"**，两边各自持有调度的一部分状态。

### 2.4 编排层的对象与状态归属

Ray编排不是一个单例controller，而是几个Actor与一个driver函数共同组成的控制面。把每个对象的状态列出来，可以看到哪些状态是真正的"长生命周期"，哪些只是调用参数：

| 对象 | 生命周期 | 持有的状态 | 与其他对象的边界 |
| --- | --- | --- | --- |
| driver里的`train()`/`train_async()` | 整个训练过程 | rollout循环下标、当前future、`rollout_data_curr_ref`、训练步计数 | 不持有GPU；所有实际工作通过`ray.get`/remote调用发起 |
| `RolloutManager`（Ray Actor，`num_cpus=1,num_gpus=0`） | 整个训练过程 | `args`、`data_source`、`generate_rollout`/`eval_generate_rollout`函数、`servers`字典、`rollout_id`、health monitors、`rollout_engine_lock`、`train_parallel_config` | 管理推理服务与rollout数据；不训练；不持有模型权重 |
| `RolloutServer`/`ServerGroup` | 随server启动创建，可recover | 每个模型的server groups、router地址、`update_weights`标志、`needs_offload`、`num_new_engines`、GPU偏移、引擎句柄 | 只负责一组同构引擎的启停、offload/onload、故障重建 |
| `VLLMEngine`（Ray Actor） | 随引擎进程 | vLLM子进程/外部服务地址、拓扑、`weight_version`、server args、router注册状态 | 只负责引擎进程生命周期与权重接收；推理逻辑在vLLM进程内 |
| `RayTrainGroup` | 整个训练过程 | 训练Actor句柄数组、placement group与bundle indices | 只做训练Actor的创建、初始化、train/update/save的转发 |
| `MegatronTrainRayActor` | 整个训练过程 | Megatron模型/optimizer/scheduler、并行进程组、`TensorBackuper`与各tag、`weights_backuper`、`weight_updater`、`prof` | 同时持有训练模型与CPU权重备份；不管理推理服务 |
| `vllm-router`进程 | 随模型启动 | worker注册表、路由策略、Prometheus指标端点 | 由`start_rollout_servers`拉起；负责把请求按策略分发到引擎 |

这张表解释了vime控制面的一个特点：**"训练循环"不在某个Actor内部，而在driver函数里**；`RolloutManager`负责生成与数据调度，`RayTrainGroup`负责训练执行，`VLLMEngine`负责推理进程，真正的顺序编排（generate→train→save→offload→update→eval）由`train.py`/`train_async.py`显式写出来。这样做的好处是同步/异步两种循环可以复用同一组Actor，代价是控制流被切成remote调用，排障时要跨多个Actor看日志；源码里不少状态（如`num_new_engines`、`rollout_engine_lock`）就是为了在这种跨Actor调用下维持一致性。

### 2.5 权重更新频率与训练步的边界

同步训练里训练步由`global_batch_size`（按rollout计数）决定，一轮rollout可能产生多个训练步（当`rollout_batch_size * n_samples_per_prompt > global_batch_size`时，`build_dp_schedule`按每`global_batch_size`个rollout切一步）；每步结束后可以保存、offload、更新权重。`update_weights_interval`只在`train_async.py`里使用：每积累若干rollout才把当前actor权重推到vLLM，中间的rollout继续用上一版权重生成，这就是异步训练里staleness的来源。vime把"训练步"和"rollout"拆成两个计数，并用`rollout_id`把一条轨迹的训练样本归组，目的是让loss、指标和权重更新都能按rollout对齐；`train_async.py`在更新权重前必须先同步下一轮rollout future，说明它没有实现"权重更新时允许生成继续"的协议，只是把"下一步生成"与"当前步训练"重叠起来。对想做真正异步、带版本准入的读者，这个边界比源码里任何单点优化都更重要。

## 3. Rollout入口与奖励：把生成结果变成可训练数据

### 3.1 生成入口与并发的全局状态

普通rollout函数的默认实现是`vime/rollout/vllm_rollout.py`。`GenerateState`是一个`SingletonMeta`单例（[vllm_rollout.py:101-163](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/vllm_rollout.py#L101-L163)），持有tokenizer/processor、按`vllm_server_concurrency * rollout_num_gpus // rollout_num_gpus_per_engine`算出的并发信号量、采样参数、deterministic推理时的每样本seed、以及DP均衡计数。它用`reset()`在每次rollout开始时清空`pendings`/`remaining_batch_size`/`aborted`，用`submit_generate_tasks`把每个group的生成任务塞进`pendings`集合；`dp_rank_context`则在vLLM的DP rank之间按当前计数最少者分配请求，避免某个DP rank排队过长。这是一个**进程级共享状态**：多个`generate_and_rm_group`协程共享同一个信号量、同一个tokenizer和同一组采样默认值，所以`reset()`的时机和`aborted`标志的清理必须和rollout生命周期严格对齐。

`generate_rollout_async`（[vllm_rollout.py:575-666](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/vllm_rollout.py#L575-L666)）的主循环是"不断从DataSource取over-sampling的group、提交任务、等`FIRST_COMPLETED`、按动态过滤器决定是否保留、直到凑够`rollout_batch_size`组"。这解释了为什么vime需要`rollout_batch_size`和`n_samples_per_prompt`两套计数：训练步按rollout计数，而一组里生成多个response；动态过滤丢掉低质量组时减少的是"已凑够的batch数"，需要继续补采样。循环结束后会`abort`仍未完成的请求、把aborted样本加回`DataSource`，然后对结果按`sample.index`排序；排序是为了让同样配置下的样本顺序可复现，也让rollout_id与样本顺序的映射稳定。最后返回`RolloutFnTrainOutput(samples=data, metrics=...)`，`metrics`里包含动态过滤各原因的丢弃计数。

### 3.2 奖励：按组还是按样本，决定了RM何时介入

`generate_and_rm`（[vllm_rollout.py:408-470](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/vllm_rollout.py#L408-L470)）先检查样本是否已完成/截断，再在`state.semaphore`保护下调用自定义生成函数或默认`generate`，然后视`args.group_rm`决定是否立刻算奖励。若`group_rm`为真，`generate_and_rm`直接返回样本，由`generate_and_rm_group`在整组`asyncio.gather`完成后统一调`batched_async_rm`（[vllm_rollout.py:478-516](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/vllm_rollout.py#L478-L516)）；否则每个样本在`generate_and_rm`内部调`async_rm`。两种模式决定了奖励函数看到的粒度：有些奖励（比如依赖整组答案分布的）必须按组算，有些（如单题数学验证）按样本算即可。`generate`本身在请求vLLM时通过`/inference/v1/generate`拿到`token_ids`和逐token logprob，再回填`sample.tokens`、`response_length`、`rollout_log_probs`、`routed_experts`等字段；如果启用了`partial_rollout`且`mask_offpolicy_in_partial_rollout`，还会把之前已有的response的`loss_mask`置0，把"上一版权重生成的旧token"排除在loss之外。

`rm_hub`（[rm_hub/__init__.py:55-105](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/rm_hub/__init__.py#L55-L105)）是一个"按字符串分发的注册表+远程HTTP客户端"：`async_rm`优先用`custom_rm_path`动态加载的函数；否则从样本metadata或`args.rm_type`取`rm_type`，支持`remote_rm`（POST prompt/response/label到远程RM，带指数退避重试）、`deepscaler`、`dapo`、`math`、`f1`、`gpqa`、`ifbench`、`random`；`batched_async_rm`在自定义RM存在时要求批量实现，否则`asyncio.gather`并行调用`async_rm`。奖励值可以是标量，也可以是dict（`_post_process_rewards`用`sample.get_reward_value(args)`按配置取其中一个key）；`rollout.py`在GRPO/GSPO/REINFORCE++ baseline且开启`rewards_normalization`时，先构造一维张量`rewards = torch.tensor(raw_rewards, dtype=torch.float)`，当`rewards.shape[-1] == n_samples_per_prompt * rollout_batch_size`时`reshape(-1, n_samples_per_prompt)`按组做均值归一化，否则（各组样本数不齐，例如fan-out或不等长分组后）执行`rewards.view(-1, rewards.shape[-1])`退回`(1, N)`按整批单一组归一化，再按`grpo_std_normalization`决定是否除以标准差，最终把`raw_rewards`和归一化后的`rewards`一起写进训练数据（[rollout.py:622-647](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L622-L647)）。这里的分工很清晰：RM负责给每个response打分，RolloutManager负责按张量形状做组归一化，训练侧负责把reward变成token级advantage和loss。

### 3.3 DataSource与rollout buffer：样本队列的两种边界

`DataSource`（[data_source.py:17-46](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/data_source.py#L17-L46)）是rollout数据的上游抽象：`get_samples(num_samples)`取一批prompt组，`add_samples`回填样本，`save/load(rollout_id)`持久化数据源状态，`__len__`给出总量。`RolloutDataSource`从数据集与buffer里取样本，`RolloutDataSourceWithBuffer`在其上加一层buffer，`pop_first`负责按rollout顺序弹出；`RolloutManager.__init__`用`load_function(args.data_source_path)`选具体实现，`create_rollout_manager`在`rollout_global_dataset`时调用`rollout_manager.load(start_rollout_id-1)`恢复数据源，训练循环里`rollout_manager.save(rollout_id)`把游标存回去。这个边界的意义在于：**样本队列的进度是跨rollout持久化的**，所以断点续训时不仅模型权重要对，数据源读到哪一条也要对；`get_samples`是"取prompt"而不是"生成response"，response与reward状态在每次rollout内生成、不跨rollout保存（除非走rollout buffer）。

`vime_plugins/rollout_buffer`把这条边界推到了训练进程之外：它是一个独立的FastAPI服务，用`BufferQueue`/`RolloutBuffer`（[buffer.py:216-253](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime_plugins/rollout_buffer/buffer.py#L216-L253)）缓存rollout数据，`discover_generators`从`generator/`目录加载以`_generator.py`结尾、定义`TASK_TYPE`和`run_rollout`的插件。它提供`/buffer/write`、`/get_rollout_data`、`/start_rollout`三个HTTP入口（[buffer.py:259-329](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime_plugins/rollout_buffer/buffer.py#L259-L329)），让外部agent框架可以把轨迹写进buffer、训练侧按需读，或让buffer主动触发一轮rollout。这是一个"离线/异步轨迹生成"的边界：buffer服务持有样本队列，训练进程只通过HTTP消费，不共享GPU生命周期；它和主`RolloutManager`的`DataSource`是两套可替换的数据源路径，不应混为一谈。

### 3.4 评估、流式与全异步变体

同一个`rollout_function_path`接口还承载评估与几种生成变体。`eval`走`eval_rollout`/`eval_rollout_single_dataset`（[vllm_rollout.py:672-786](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/vllm_rollout.py#L672-L786)），按`args.eval_datasets`逐数据集生成并聚合成`RolloutFnEvalOutput`；它在训练权重更新后执行，不更新模型，也不参与rollout数据队列。`vllm_streaming_rollout.py`提供`generate_streaming`，用于在生成过程中做partial rollout/早停；`fully_async_rollout.py`提供`AsyncRolloutWorker`与`generate_rollout_fully_async`，用常驻后台worker维护在途trajectory池；`sft_rollout.py`跳过推理直接使用标注数据；`on_policy_distillation.py`用于在线蒸馏。它们都通过`call_rollout_fn`（[base_types.py:20-26](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/rollout/base_types.py#L20-L26)）返回统一的`RolloutFnTrainOutput`/`RolloutFnEvalOutput`，但持有的状态机不同：流式变体持有未完成的生成流，全异步变体持有跨rollout的在途池，评估变体持有按数据集分组的评测结果。把这些变体当成"同一个generate函数的不同参数"会低估它们的并发语义，下文以主路径`generate_rollout_async`为参照分析并发与队列状态。

## 4. Agent适配层：在API边界截获token

### 4.1 HTTP适配层与API边界

在agentic RL里，agent loop由外部runtime驱动（比如沙箱里的coding agent、Claude Code或一个自定义的多轮工具调用循环）。框架不接管它的控制流，只能看到它发给LLM的HTTP请求。训练却需要token级的prompt、response、loss mask和rollout logprob，而且多轮对话里每一轮的prompt都包含前几轮的prompt+output。**只有在API边界上，才能同时拿到"这一轮发给模型的完整token序列"和"模型这一轮生成了哪些token"**；到了rollout层，请求已经是一次完整的`/generate`，多轮结构就丢了。vime的agent层因此把自己定位成一个"OpenAI/Anthropic协议到vLLM `/inference/v1/generate`的桥，加上token级轨迹记录"，而不是一个完整的agent runtime：agent loop、工具执行、沙箱都留给外部（`examples/coding_agent_rl`里的E2B沙箱和agent脚本就是例子）。

`BaseAdapter`（[agent/adapters/common.py:38-73](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/common.py#L38-L73)）是每个会话的宿主：`store`存session_id→Session，`inflight`记录该会话正在跑的asyncio任务，`closed`标记已关闭会话；`app`是aiohttp应用，用`web.AppKey`挂上adapter、tokenizer、vLLM URL、tool parser和reasoning parser。`AdapterChain`（[common.py:26-35](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/common.py#L26-L35)）保存协议无关的链状态：system prompt哈希、累积的chat messages、tools schema、已处理消息计数与哈希、以及`TurnRecord`列表。它把"协议差异"隔离在OpenAI/Anthropic两个adapter里，把"怎么把一轮轮的token记录拼成训练轨迹"留给trajectory层。

`call_vllm_generate`（[common.py:222-285](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/common.py#L222-L285)）负责真正发请求：它把采样参数映射成vLLM的`max_tokens`/`logprobs`等字段，设置`max_context_tokens`上限，在`session_id`非空且不等于`"default"`时带上`x-session-id`请求头（让vllm-router按session做consistent hash，减少同一会话跨引擎切换），然后从响应的`choices[0]`里同时取`token_ids`和`logprobs.content`，返回`TurnRecord(prompt_ids, output_ids, finish_reason, output_log_probs)`。之所以在这里就取logprob，是因为训练侧需要`rollout_log_probs`做off-policy修正/重要性采样；如果等消息文本回传后再重新tokenize，既拿不到逐token对齐的logprob，也可能因chat template差异导致token序列不一致。此外，`handler_cancellation=True`的配置保证当agent客户端断开连接时，取消的HTTP handler会连带取消对vLLM的请求，避免残留inflight请求与后续的offload竞争（见`examples/coding_agent_rl/generate.py:106-116`）。

### 4.2 从TurnRecord到训练样本：合并、漂移与fan-out

`trajectory.py`负责把多轮记录还原为线性训练序列，关键在于前缀漂移处理。`TurnRecord`（[trajectory.py:17-29](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/trajectory.py#L17-L29)）记录单轮assistant生成的完整`prompt_ids`、`output_ids`、`finish_reason`和逐token logprob；`TokenSegment`（[trajectory.py:33-40](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/trajectory.py#L33-L40)）是"一段可用于训练"的prompt+response+loss_mask+rollout_log_probs。`merge_turns`（[trajectory.py:85-151](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/trajectory.py#L85-L151)）把同一段对话的多个`TurnRecord`回放成一条线性token序列：第一轮的prompt成为段prompt；后续轮的prompt若以当前prompt为前缀，则只把多出来的suffix当作"非模型上下文"拼进response、并把对应`loss_mask`设为0；如果prompt在某轮**与前缀不一致**，说明agent改写了历史（例如上下文压缩、系统消息变化）：若prompt base改变，代码会原地清空旧积累并从新prompt重新开始单段（`merge_turns`只返回单个`TokenSegment | None`）；若分岔落在已有模型输出内部，代码会截断漂移点之后的token（`[matched_len:]`），并把该轮漂移点之前的已保留前缀`loss_mask[start:matched_len]`和`rollout_log_probs[start:matched_len]`置0（多段`TokenSegment`则由adapter层的`Session.segments`封存后经`merge_turn_segments`逐段合并）。这个"前缀漂移"处理是agent轨迹训练最容易被忽略的坑：直接把每轮的response拼在一起，会把已不作为条件的token错算成loss目标。

`merge_turn_segments`把多个`TurnSegment`分别合并为`TokenSegment`；`write_segment_to_sample`把`prompt_ids+response_ids`写回`Sample.tokens`，设置`response_length`、`loss_mask`、`rollout_log_probs`、`response`、`reward`和`status`；`fan_out_sample_segments`（[trajectory.py:177-208](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/trajectory.py#L177-L208)）则把一条轨迹拆成多个`Sample`，每个segment一个样本，reward按`k`均分，**所有sibling共享同一个`rollout_id`**，metadata里记录`segment_idx`和`num_segments`。这个共享`rollout_id`是前面`rollout_mask_sums`和训练侧per-rollout归约能正确工作的前提：一条agent轨迹如果被压缩切成两段，训练时它们应被视为同一条rollout的两个训练样本，而不是两条独立rollout。`examples/coding_agent_rl`用`AnthropicAdapter`加E2B沙箱演示了完整闭环：agent在沙箱里运行，回调adapter的HTTP端口，运行结束后`finish_session`返回TokenSegments，`_merge_samples`把沙箱评测得到的reward与轨迹合并，再由`fan_out_sample_segments`产出一到多个Sample（[generate.py:85-125](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/examples/coding_agent_rl/generate.py#L85-L125)、[141-163](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/examples/coding_agent_rl/generate.py#L141-L163)）。

```python
# vime/agent/trajectory.py:191-207
k = len(segments)
per_segment_reward = float(reward) / max(1, k)
shared_rollout_id = getattr(sample, "index", None) if rollout_id is None else rollout_id
base_metadata = {**(sample.metadata or {}), **(metadata or {})}

out: list[Sample] = []
for i, segment in enumerate(segments):
    sub = sample if i == 0 else copy.copy(sample)
    write_segment_to_sample(sub, segment, per_segment_reward, tokenizer)
    sub.rollout_id = shared_rollout_id
    sub.metadata = {
        **base_metadata,
        **(segment.metadata or {}),
        "segment_idx": i,
        "num_segments": k,
    }
    out.append(sub)
return out
```

这段fan-out逻辑包含三个关键约定。第一，reward被均分到`k`个segment上，训练时每个segment的loss分母是`rollout_mask_sums`里整条rollout的mask总和，所以均分reward与共享`rollout_id`一起保证"一条轨迹的总权重仍是一份"，不会因为切成多段而把reward重复计k次。第二，第一个segment复用原`Sample`对象、其余segment用`copy.copy`浅拷贝，随后`write_segment_to_sample`覆写`tokens`/`response`/`loss_mask`/`rollout_log_probs`等字段；如果出现"sample被外部引用、又希望保留原对象"的场景，需要知道这个共享引用语义。第三，`shared_rollout_id`默认取`sample.index`，也就是"一次rollout执行一个训练样本"的默认路径下`rollout_id == index`；只有压缩/subagent拆分的路径才需要显式传`rollout_id`，这条向后兼容约定写进了`Sample.rollout_id`的注释（[types.py:14-21](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/types.py#L14-L21)）。

<div align="center">
  <img src="./pics/vime-agent-trajectory-fanout.svg" alt="Agent多轮轨迹的Token序列合并、前缀漂移分岔、Fan-Out与DP调度契约图" width="100%">
</div>

从状态所有权看，agent层的边界非常清楚：它拥有**会话到TurnRecord到TokenSegment**的转换，以及loss_mask与rollout logprob的token级对齐；它不拥有奖励计算、不拥有agent循环、不拥有限制生成长度的调度、也不拥有沙箱生命周期。协议格式由OpenAI/Anthropic API定义，tokenizer由HuggingFace提供，`/inference/v1/generate`由vLLM提供，沙箱由E2B或用户自己的runtime提供；vime只拥有"把这些拼成可训练样本"的那一层。

### 4.3 两种协议入口与工具解析

适配层同时提供两套HTTP入口。`OpenAIAdapter`（[openai.py:44-68](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/openai.py#L44-L68)）注册`/v1/chat/completions`与`/v1/responses`，前者走`_handle_chat_completions`→`_run_turn`，返回`_chat_completion_response`或SSE流；后者走`_handle_responses`，把Responses API的`input`/`instructions`转成chat messages，再用`_response_response`/`_stream_response`返回。`AnthropicAdapter`（[anthropic.py:56-83](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/anthropic.py#L56-L83)）注册`/v1/messages`与`/v1/messages/count_tokens`，并把Anthropic的system/tools/messages翻译成chat格式；它的`Session`比OpenAI多一个`active_sub`子链，用来处理subagent或上下文压缩时切出的子会话；`finish_session`会把子链和主链分别封成`TurnSegment`再合并。两者都继承`BaseAdapter`，共享`AdapterChain`的链状态和`call_vllm_generate`的token/logprob捕获。

会话隔离由两层机制保证。其一是`Session.lock`：`_run_turn`在一轮请求里先拿session锁，再做`_build_prompt`→`_generate`→`_parse_turn`→追加`target.turns`，保证同一会话的多轮请求不会并发改写`chat_messages`或`turns`；其二是`request_session_id`（[common.py:108-132](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/common.py#L108-L132)）：优先取`Authorization: Bearer ...`，传入`body`时依次取`metadata.session_id`或`user`，默认`include_x_api_key=False`（`OpenAIAdapter`直接传`body=body`而不读`X-Api-Key`，`AnthropicAdapter`则显式传`include_x_api_key=True`以回退到`X-Api-Key`），均缺失时返回`"default"`。这个`session_id`既用于适配器的`store`隔离，也会在`session_id`非空且不等于`"default"`时作为`x-session-id`传给vllm-router做consistent hash路由（[common.py:255](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/adapters/common.py#L255)）。对agent RL来说，这层隔离直接决定"同一会话的请求是否落到同一个引擎、能否命中同一份prefix cache"。

输出解析与工具调用在`parsing.py`里集中处理：`parse_model_output`（[parsing.py:24-56](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/parsing.py#L24-L56)）把模型文本拆成`reasoning`、`text`和`tool_uses`：`reasoning_parser`配置了就把思考段解析**委托给vLLM的`ReasoningParserManager`**（并带`</think>`兜底），`tool_parser`配置了就在`parse_tool_uses`里**委托vLLM的`ToolParserManager`**（解析出的工具参数按JSON解析），没有解析结果时再退回`parse_xml_tool_uses`解析Anthropic风格XML；两个parser名都由启动参数传入。它的边界也很清楚：**vime不定义工具调用格式，也不执行工具**，它只负责按配置把模型输出解析成协议层的`tool_use`块，再由agent客户端执行并把结果作为下一轮消息传回来。这个设计让同一套适配层可以服务不同agent框架，但也意味着tool parser必须与模型/agent使用的格式匹配，否则会出现"模型输出了工具调用、适配层解析不到"的情况；因此格式选择完全依赖启动参数配置，代码没有自动探测机制。

沙箱是另一条边界。`vime/agent/sandbox.py`定义了一个`Sandbox` Protocol和`E2BSandbox`实现（[sandbox.py:27-55](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/agent/sandbox.py#L27-L55)），提供`exec`/`write_file`/`read_file`，内部用E2B RPC和重试封装；`examples/coding_agent_rl/generate.py`选择在自定义`generate`函数里用它的方式，把agent运行、diff捕获、测试执行放进沙箱，而LLM请求通过`AnthropicAdapter`回到vLLM。注意`examples/coding_agent_rl`的沙箱逻辑在示例目录里，不是`vime/agent`的强制依赖；`vime/agent/sandbox.py`把`e2b`的import放在`E2BSandbox.__aenter__`等方法内部，`vime/agent/__init__.py`并不导入沙箱，示例只是在这套Protocol之上构建任务逻辑。这也说明Agent适配层是一个"可被多种agent runtime复用的协议桥"，而不是vime内置的agent执行引擎。

## 5. Megatron训练后端：并行、数据切片与模型标签

### 5.1 初始化与模型标签

`MegatronTrainRayActor.init`（[actor.py:44-167](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L44-L167)）先`monkey_patch_torch_dist()`，再走`TrainRayActor.init`建分布式进程组和Gloo组，然后`init(args)`初始化Megatron、建模型/optimizer/scheduler，并从checkpoint恢复`start_rollout_id`。接下来它建立`TensorBackuper`（[utils/tensor_backper.py:42-74](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/tensor_backper.py#L42-L74)），把当前actor权重备份到CPU pinned内存；如果`with_ref`，用`load_other_checkpoint("ref", args.ref_load)`加载ref并备份；如果启用OPD，再加载teacher；如果`keep_old_actor`，还会加载old_actor并可能备份rollout_actor。最后按`colocate`选择`UpdateWeightFromTensor`或`UpdateWeightFromDistributed`，并把`weights_getter`设为`weights_backuper.get("actor")`。

`TensorBackuper`的状态模型是理解vime权重同步的钥匙。`_TensorBackuperNormal.backup(tag)`为每个参数分配一个`torch.empty_like(param, device="cpu", pin_memory=True)`，把GPU参数`copy_`过去并同步；`get(tag)`返回这组CPU张量；`restore(tag)`反向拷回；`copy(src,dst)`在CPU备份之间复制。`_TensorBackuperNoop`则只保存参数哈希、在`get/restore`时校验，用于`single_tag`场景。这意味着**训练Actor同时持有GPU上的活模型和在CPU上的多份权重备份**：`actor`在每次训练步结束后备份（[actor.py:544-545](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L544-L545)），`ref`在`ref_update_interval`时更新，`teacher`在加载时备份，`old_actor`/`rollout_actor`服务于`keep_old_actor`的队列式更新。这些CPU备份不只是为切换模型，更是**权重同步的数据源**：`update_weights`里的`weights_getter`读的是备份，不是GPU上的活模型，所以训练GPU可以被`torch_memory_saver`暂停、通信组可以被销毁，权重同步仍能按备份继续跑。

`train_actor`（[actor.py:433-558](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L433-L558)）把标签切换用到了训练前的多个forward：先用`_switch_model("ref")`算ref logprob，再`_switch_model("teacher")`算teacher logprob，再`_switch_model("old_actor" if keep_old_actor else "actor")`；若启用了critic，还会从`external_data`接收critic返回的value。`_switch_model`只是`weights_backuper.restore(tag)`，把对应tag的CPU备份拷回GPU参数，并把`_active_model_tag`设为该tag。这种"同一份模型内存、按tag换权重"的设计，让ref/teacher/old_actor不需要各自再加载一份完整Megatron模型；代价是每切一次tag就要做一次全参数H2D拷贝，且CPU里要存对应份数的备份。`compute_log_prob`用`forward_only`跑一遍并返回logprob/entropy；`_switch_model("actor")`切回后计算advantage和train。训练结束后`weights_backuper.backup("actor")`把新权重写回CPU备份；如果到了`ref_update_interval`，再`backup("ref")`把ref更新为当前actor。

### 5.2 CP与loss：切在数据侧，缩放对齐Megatron

vime的CP不是FSDP2那种"在single-controller里pad+chunk+ring attention"，而是嵌入Megatron的CP框架：`train_parallel_config`里的`cp_size`来自`mpu.get_context_parallel_world_size()`，数据侧由`DataIterator`按`micro_batch_indices`取样本、`get_batch`构造`PackedSeqParams`。`get_batch`（[data.py:28-129](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/data.py#L28-L129)）的`thd`路径会：把每条序列用`slice_with_cp`切成本rank的两段，拼成一条本地token流，补齐到`tp_size × pad_multiplier`的倍数，构造`cu_seqlens_q/kv`和`PackedSeqParams`；当`qkv_format == "bshd"`时走另一条按`max_seq_lens`切分的路径。`allgather_cp`模式（用于DSA等需要全局attention的模型）先把所有序列拼成全局流、按`cp_size * pad_size`补齐、再均匀`chunk`。因此"序列边界"和"CP切分"在vime里由Megatron的`PackedSeqParams`承载，而不是像FSDP2后端那样由`.bin`文件或`data_packing.py`自己打包；两者共享的是`R`/`response_length`/`loss_mask`这些数据契约。

`get_sum_of_sample_mean`（[cp_utils.py:53-138](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/cp_utils.py#L53-L138)）处理CP下loss的正确归约：CP=1时按`response_lengths`切`x`、乘`loss_mask`、除以`sample_denoms`；CP>1时先为每条样本算出它的两段chunk对应的`loss_mask`切片，拼接成`cp_chunk_lengths`，再按chunk长度切`x`并用chunk mask求和，分母仍用样本/rollout级别的`sample_denoms`，与`rollout_mask_sums`配合保证CP切分不会改变每条rollout在loss里的权重。`allgather_cp`下若某个CP rank没有loss token，`loss_function`（[loss.py:1208-1209](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/loss.py#L1208-L1209)）还会额外加一个`0 * logits.sum()`，避免该rank不参与CP gather的backward而让其他rank死锁；完整的loss分发与缩放口径见5.4节。

### 5.3 训练、checkpoint与HF导出

`model.train`（[model.py:613-845](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/model.py#L613-L845)）是Megatron的train loop：按micro-batch执行`forward_step`/`loss_func`、累积梯度、做optimizer step、记录grad norm与指标；`train_one_step`里还包含`custom_before_train_step_hook`、MTP loss记录、CI校验等。`save_model`（[actor.py:560-585](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L560-L585)）在offload_train时会先`wake_up()`（保存需要NCCL通信）、等异步保存完成、调用`save(rollout_id, ...)`，如果配置了`save_hf`且是actor，再走`save_hf_model`，最后`sleep()`。这里的`rollout_id`作为iteration传入Megatron的`save_checkpoint`，所以checkpoint目录里的iteration与rollout进度对齐，加载后`start_rollout_id = loaded_rollout_id + 1`；HF导出则按`save_hf`路径格式化`rollout_id`。`load_checkpoint`（[checkpoint.py:97-152](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/checkpoint.py#L97-L152)）同时支持Megatron checkpoint与HF checkpoint：前者走Megatron的`load_checkpoint`，后者只支持`megatron_to_hf_mode == "bridge"`，用`AutoBridge.load_hf_weights`加载；这意味着"从HF初始化"和"从Megatron恢复"是两条不同的加载路径，不能混用。

### 5.4 优势估计、loss分发与指标口径

训练侧把奖励变成梯度的链路分成两段。`compute_advantages_and_returns`（[loss.py:574-640](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/loss.py#L574-L640)）根据`args.advantage_estimator`支持`grpo`/`gspo`/`ppo`/`reinforce_plus_plus`/`reinforce_plus_plus_baseline`：先算KL（`kl_coef==0`时置零，不依赖ref），再由`custom_advantage_function_path`或对应estimator产生`advantages`/`returns`；`normalize_advantages`会在DP组内用masked统计量做whitening，`rollout_log_probs`与`log_probs`的选择由`use_rollout_logprobs`决定。`loss_function`（[loss.py:1140-1242](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/loss.py#L1140-L1242)）再按`loss_type`分发到policy/value/sft/custom，用`get_sum_of_sample_mean`把per-token loss归约为样本/rollout均值，并做两步缩放：

```python
# vime/backends/megatron_utils/loss.py:1211-1220
# Here we need to divide by cp_size because to cancel the multiply in Megatron.
if not args.calculate_per_token_loss:
    loss = (
        loss
        * num_microbatches
        / step_global_batch_size
        * mpu.get_data_parallel_world_size(with_context_parallel=True)
    )
else:
    loss = loss * mpu.get_context_parallel_world_size()
```

这里的`dp_with_cp`和CP因子是vime训练口径最容易读错的地方（注意`loss.py:1211`的上游注释写了"divide by cp_size"，但实际代码执行的是乘法）。per-rollout-mean模式下，loss先按`num_microbatches / step_global_batch_size`缩放，再乘`dp_world_size(with_context_parallel=True)`，目的是抵消Megatron在DP×CP组内对梯度的平均，让每个micro-batch贡献的权重回到"按rollout数平均"；per-token-loss模式下则乘`cp_size`，因为CP各rank用完整mask算出相同的`num_tokens`，需要在指标归约时用`cp_size`抵消重复计数。`reduce_train_step_metrics`（[cp_utils.py:139-180](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/cp_utils.py#L139-L180)）把每个micro-batch的`values`先在DP×CP组内all-reduce，再按`cp_factor`和`step_global_batch_size`（per-rollout）或`num_tokens`（per-token）求平均；`rollout_mask_sums`则是per-rollout mean的样本级分母。把这三条口径放在一起看：

| 口径 | 分母 | CP处理 | 适用 |
| --- | --- | --- | --- |
| per-sample mean（旧路径） | 每条样本自己的`loss_mask.sum()` | chunk mask按样本chunk切分 | 没有fan-out的普通rollout |
| per-rollout token-weighted mean（当前默认路径） | 同一条rollout所有sibling的mask总和 | chunk mask切分，分母来自`rollout_mask_sums` | 多轮/agent fan-out，需要一条轨迹一个权重 |
| per-token loss | 全局有效token数 | loss乘`cp_size`，指标归约再除`cp_size` | 需要按token加权而不是按rollout加权 |

指标侧还有`gather_and_reduce_log_dict`/`rollout_log_metric_contribution`等helper（[cp_utils.py:183-246](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/cp_utils.py#L183-L246)），负责把`log_rollout_data`/`log_perf_data`的per-rank量和rollout侧指标在DP×CP组内对齐。它们的注释里专门写了"Σsum/Σcount与train_one_step对同批样本的数值一致"，这说明vime把"指标口径"当成和loss同等重要的契约来维护；如果只改loss缩放而不管指标归约，训练日志里的reward/KL/ppl会看起来正常但实际与优化目标不一致。

## 6. 权重同步：HF权重块如何落到vLLM

### 6.1 统一抽象：先把Megatron权重变成HF命名

无论colocate还是disaggregated，vime先把训练侧参数转换成HuggingFace命名，再分块交给传输层。`HfWeightIteratorBase`（[hf_weight_iterator_base.py:4-29](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/hf_weight_iterator_base.py#L4-L29)）是一个只有`create`和`get_hf_weight_chunks`的抽象：按`args.megatron_to_hf_mode`选`raw`→`HfWeightIteratorDirect`或`bridge`→`HfWeightIteratorBridge`，构造时传入`model_name`和`quantization_config`。

`HfWeightIteratorDirect`（[hf_weight_iterator_direct.py:18-103](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/hf_weight_iterator_direct.py#L18-L103)）的工作量主要在三件事：一是`_get_megatron_local_param_infos`在PP/EP组内交换参数元信息，解决PP各stage、EP各expert和MTP层的参数归属，并按`src_rank`对齐所有rank看到的参数表；二是把本地参数按`update_weight_buffer_size`分桶，桶内通过PP/EP broadcast补齐到所有rank、再通过`all_gather_params_async`在TP组内all-gather成完整参数；三是调`convert_to_hf`把Megatron参数名/张量转成HF命名（QKV合并拆分、MoE expert重命名等）。它把"Megatron的TP/PP/EP布局"和"HF的统一命名"解耦成了两步：先恢复到完整参数，再按HF规则转换。

`HfWeightIteratorBridge`（[hf_weight_iterator_bridge.py:39-80](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/hf_weight_iterator_bridge.py#L39-L80)）走Megatron Bridge的`AutoBridge`：先加载`vime_plugins.megatron_bridge`注册的VLM/特殊模型bridge，构造`conversion_tasks`，再用`export_hf_weights(self.model, cpu=False, ...)`流式导出，并在导出后应用量化处理器（`quantize_params`）。`_process_conversion_tasks`会把`megatron_local_weights`（来自`TensorBackuper`的CPU备份）搬到CUDA后再交给Bridge；`_patch_bridge_expert_cache_to_cpu`则把GPT-OSS专家的中间字典放CPU，避免colocate时vLLM和Megatron共用GPU导致OOM。`raw`与`bridge`的区别在于转换规则的来源：`raw`由`megatron_to_hf/`按模型注册的函数完成，`bridge`则走Megatron Bridge的通用任务图；前者需要为每个模型写转换函数，后者依赖Bridge对模型结构的理解。

权重同步的入口在`MegatronTrainRayActor.update_weights`（[actor.py:587-646](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L587-L646)）。它先按fault tolerance需要恢复挂掉的引擎，取可更新的engines与lock，决定是否需要重连通信组；注意`reconnect_rollout_engines = offload_train and use_critic and not colocate`和`elif offload_train: reload_process_groups()`：**训练侧sleep时销毁的Megatron通信组，在权重同步前要重建**，因为`trainer_send_weights`等需要NCCL；随后在`torch_memory_saver.disable()`上下文里调用`weight_updater.update_weights()`（避免暂停状态阻止权重搬运），最后按需`destroy_process_groups()`或重新`sleep()`。CI会随机挑一个引擎比较`get_weight_version()`与updater的版本，确保权重版本一致。

### 6.2 两条传输路径：CUDA IPC与NCCL广播

`UpdateWeightFromTensor`（[update_weight_from_tensor.py:127-383](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/update_weight_from_tensor.py#L127-L383)）服务colocate路径，其机制是通过CUDA IPC句柄与Ray ObjectRef把权重块交给vLLM worker重建加载：

1. 为每个colocated引擎按GPU范围建一个Gloo子组（`_ipc_gather_group`），组内各训练rank把本rank要传的HF权重块建成CUDA IPC句柄：`_build_ipc_update_info_from_named_tensors`对每个tensor做`reduce_tensor`，返回按物理GPU UUID索引的`(rebuild_func, ipc_args)`，并保留`weight_refs`防止生产端存储被提前释放。
2. 组内用`all_gather_object`收集各rank的IPC payload（cloudpickle+base64），由组源rank合并成每个参数对应各GPU的句柄表，再通过Ray调用引擎的`update_weights_from_tensor`。
3. 引擎侧通过`/collective_rpc`把`update_info`转给vLLM worker；`vLLMColocateWorkerExtension.update_weights_chunk`用`cloudpickle`还原句柄、按物理GPU UUID找到本卡句柄、用`rebuild_cuda_tensor`取回权重，再`model.load_weights`（checkpoint格式）或逐参数`copy_`（非checkpoint格式），最后`torch.accelerator.synchronize()`。
4. 每块传完后`del long_lived_tensors, hf_named_tensors`并`torch.cuda.ipc_collect()`，让allocator回收显存、释放已被消费者关闭的IPC缓存；整轮结束再collect一次，并在每个slot上`finish_weight_update`。

这个设计把"训练rank的GPU张量"和"vLLM worker进程的模型加载"直接连起来，省掉了把权重序列化到CPU再反序列化的往返。代价是IPC的生命周期管理很敏感：发送端必须活到接收端打开句柄，接收端必须按UUID找对GPU（尤其`CUDA_VISIBLE_DEVICES`顺序不一致时），每个slot还要先`start_weight_update`再传、传完`finish_weight_update`。`UpdateWeightFromTensor`还支持混合部署：`connect_rollout_engines`会把GPU范围与actor重叠的引擎归为colocate、其余归为distributed，`use_distribute = len(rollout_engines) > colocate_engine_nums`，同一份`update_weights`里可以同时走IPC和NCCL。

`UpdateWeightFromDistributed`（[update_weight_from_distributed.py:43-482](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/update_weight_from_distributed.py#L43-L482)）用于非colocate（或混合部署里的远程引擎）。它按PP stage建NCCL"vime-pp_{pp_rank}"组：`_is_pp_src_rank`是CP/DP=0且TP=0的rank，group的world_size为所有引擎GPU数+1，引擎通过`NCCLWeightTransferEngine`加入。`update_weights`流程是：暂停生成、刷prefix cache、可选的INT4/FP4预处理→`start_weight_update`→`_send_weights`→`finish_weight_update`→可选的量化后处理→`continue_generation`。`_send_weights`先发非专家参数：每个PP源rank对本地非专家参数做TP all-gather、`convert_to_hf`、按`update_weight_buffer_size`分桶；再发专家参数：先TP gather、按EP组再gather、转换、分桶；每个桶在`rollout_engine_lock`保护下广播（防止NCCL deadlock），广播前先RPC告诉引擎`names/dtypes/shapes`和`group_name`，然后`NCCLWeightTransferEngine.trainer_send_weights`把tensor从训练rank 0广播到各引擎。`vllm_weight_sync_packed`为真且模型没有专家参数、没有compressed-tensors量化时，会走vLLM的packed weight transfer（按桶发送一次元数据+`trainer_send_weights`，见[update_weight_from_distributed.py:174-179](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/update_weight/update_weight_from_distributed.py#L174-L179)），否则按传统逐桶广播。

两条路径共享同一个状态语义：`weight_version`在每个`update_weights`里自增，引擎成功收到后记录；`TensorBackuper`在训练步后已经保存了最新actor备份，因此权重同步不必在GPU上保留完整训练模型；`rollout_engine_lock`和`pause_generation`/`continue_generation`把"权重更新期间不生成"做成显式协议；`flush_cache`确保prefix cache不会拿旧权重缓存继续生成。这里没有跨rollout的版本准入机制：同步训练下生成和更新严格串行，因此vime的权重版本主要用于CI校验，异步生成与权重更新重叠需要另行设计版本准入协议。

<div align="center">
  <img src="./pics/vime-weight-sync-memory.svg" alt="Vime内存物理边界与TensorBackuper到vLLM的双路径权重同步图" width="100%">
</div>

### 6.3 权重同步的代价账与故障恢复

colocate路径的最后一跳是把IPC句柄汇到slot源rank并发给引擎，代码不长，但状态生命周期很敏感：

```python
# vime/backends/megatron_utils/update_weight/update_weight_from_tensor.py:367-383
local_info, weight_refs = _build_ipc_update_info_from_named_tensors(hf_named_tensors)
payload = _serialize_ipc_update_info(local_info)

# all_gather_object is monkey-patched for ReloadableProcessGroup; gather_object
# is not (it fails after a Megatron reload).
gathered_payloads = [None] * slot_size
dist.all_gather_object(gathered_payloads, payload, group=ipc_gather_group)

refs = []
if dist.get_rank() == ipc_gather_src:
    if any(p is None for p in gathered_payloads):
        raise RuntimeError(f"Missing IPC payloads in slot {ipc_gather_src}; got {gathered_payloads!r}")
    slot_infos = [_deserialize_ipc_update_info(p) for p in gathered_payloads]
    merged = _merge_ipc_update_infos(slot_infos)
    refs.append(ipc_engine.update_weights_from_tensor.remote(**merged, weight_version=str(weight_version)))

return refs, weight_refs
```

这段代码说明"每个训练rank都持有一块GPU权重，但只有slot源rank能把句柄集合发给引擎"：每个rank先把自己的HF权重块做成按物理GPU UUID索引的IPC句柄，`all_gather_object`把各rank的句柄表汇到slot源rank，源rank合并后通过`ipc_engine.update_weights_from_tensor`一次送入引擎；每个rank保留`weight_refs`直到接收端消费完。为什么用`all_gather_object`而不是`gather_object`：注释里明确说`gather_object`没有为`ReloadableProcessGroup`打补丁，在Megatron重建通信组后可能失败。这类"底层pipeline的通信组生命周期"会在权重同步的任意一次collective上冒出来，是vime要在`actor.py`里做`reload_process_groups`/`destroy_process_groups`的原因之一。

把整条回传链路的成本拆开，可以看到它由几段性质不同的搬运组成：

| 阶段 | 搬运内容 | 单位成本 | 约束/上限 |
| --- | --- | --- | --- |
| 训练备份 | 每个训练步把本地GPU参数拷到pinned CPU | 每rank本地参数×2（D2H） | 每个tag一份CPU内存；每步一次同步 |
| 取权重 | `weights_getter()`读CPU备份；direct iterator把参数搬到GPU | 每桶本地参数H2D | 分桶大小`update_weight_buffer_size` |
| 布局转换 | TP/PP/EP gather + `convert_to_hf`/Bridge导出 | 完整HF权重块 | 需要完整参数；专家参数单独gather |
| 传输 | CUDA IPC句柄/对象ref或NCCL广播 | 完整HF权重×引擎数 | IPC限同机；NCCL跨机；packed模式省元数据 |
| 接收 | 引擎worker `load_weights`/`copy_` | 完整HF权重×引擎数 | 传完flush cache/prefix cache失效 |

`weight_version`只在`update_weights`成功返回后写入引擎；CI里会随机挑一个引擎校验版本；故障恢复时，`actor.update_weights`先调`rollout_manager.recover_updatable_engines`（[actor.py:592-595](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L592-L595)），再由`num_new_engines > 0`触发`connect_rollout_engines`，这样新恢复的引擎才会加入权重传输组。`keep_old_actor`场景还会维护`rollout_actor`→`old_actor`、`actor`→`rollout_actor`的队列式备份（[actor.py:632-641](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/actor.py#L632-L641)），每份备份都是一份完整的本地权重CPU副本，且`copy`是逐tensor拷贝；这种做法以额外的CPU内存开销，换取生成使用旧权重、训练更新新权重的隔离，代价随模型规模线性增长，源码没有对它做内存上限检查。

## 7. vLLM后端与插件：vime自己做了什么，委托了什么

### 7.1 vLLM引擎生命周期与多模型部署

`VLLMEngine`（[vllm_engine.py:496-620](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/vllm_utils/vllm_engine.py#L496-L620)）是一个Ray Actor，负责"一个vLLM部署实例"的生命周期：`init`根据`VllmEngineTopology`（nnodes/node_rank/local_num_gpus/tp/pp）计算拓扑，构造`vllm serve`/`api_server`的命令行与环境变量；本地模式用`subprocess`启动子进程并轮询`/health`直到就绪，外部模式则检查已存在的HTTP服务与并行配置是否匹配；就绪后向vllm-router注册worker（`POST /workers`）。`health_generate`就是打`/health`，`simulate_crash`用于CI故障注入。`VLLMEngine`本身不实现推理；PagedAttention、调度、KV cache、TP/DP通信都是vLLM子进程的事，vime只拥有"怎么启、怎么停、怎么注册、怎么让它sleep/wake、怎么把权重灌进去"。

vime把vLLM的内存做成可独立释放/恢复的三类tag：`weights`、`kv_cache`、`cuda_graph`（[rollout.py:18-21](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L18-L21)）。`ServerGroup.offload`对需要offload的引擎调`release_memory_occupation`（[vllm_engine.py:826-835](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/vllm_utils/vllm_engine.py#L826-L835)，先`flush_cache`再`POST /sleep?level=2`）；`RolloutServer.onload_weights`先恢复`weights`（[rollout.py:328-341](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L328-L341)），`onload_kv`再通过`ServerGroup.onload()`（[rollout.py:194-196](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L194-L196)、[343-348](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/ray/rollout.py#L343-L348)）对`needs_offload`组恢复`kv_cache`和`cuda_graph`。分成两步对应[train.py:91-96](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/train.py#L91-L96)里`onload_weights`→`update_weights`→`onload_kv`的调用顺序：这样`update_weights`可以在weights就绪后、KV cache与CUDA Graph尚未重新占满显存前执行，避免显存峰值叠加，同时未更新模型也能直接沿用CPU缓存恢复权重；而`update_weights_from_disk`用于非可更新模型（如冻结的reference/reward模型），避免为了恢复权重而在CPU里留一份副本。`RolloutServer.recover`则在健康检查发现引擎崩溃后重建引擎、重新注册router并更新`num_new_engines`，下次`update_weights`会为新引擎建通信组。故障恢复的状态因此分成"谁负责检测（health monitor）""谁负责重建（RolloutServer）""谁负责补权重（train side updater）"三段，彼此通过Ray调用衔接。

多模型配置由`VllmConfig`/`ModelConfig`/`ServerGroupConfig`（[vllm_config.py:11-100](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/vllm_utils/vllm_config.py#L11-L100)）描述：每个模型可以有多个`ServerGroup`（regular/prefill/decode/placeholder/encoder），`update_weights`标志决定哪些模型接收训练权重，`ModelConfig.resolve`会在`model_path != hf_checkpoint`时默认把`update_weights`设为False。`start_rollout_servers`为每个模型启动一个`RolloutServer`和router；同一个模型内的group共享router，`ServerGroup`用`gpu_offset`映射到placement group里的GPU；`RolloutManager._get_updatable_server`只取第一个`update_weights=True`的server，代码注释也说明"multi-model weight update is not yet supported"。这划清了vime多模型支持的边界：能同时部署actor和冻结的ref/reward模型、能做PD/encoder分离，但权重更新只支持一个可更新模型。

### 7.2 插件体系：桥接、注意力与离线Buffer

`vime_plugins/`是vime的扩展层，和核心框架的关系可以按"注册点"来理解：

| 子系统 | 在哪个环节被加载 | 提供什么 | 上游依赖 |
| --- | --- | --- | --- |
| `mbridge/`（10个文件） | 初始化/加载HF权重、HF↔Megatron参数映射阶段；`vime_plugins/mbridge`通过`@register_model`声明模型映射 | 各模型的`hf_to_megatron`/`megatron_to_hf`映射与张量变换 | 外部`mbridge`包 |
| `megatron_bridge/`（2个文件） | `megatron_to_hf_mode == "bridge"`与HF checkpoint加载 | GLM4V-MoE VLM的Bridge与模型注册 | Megatron Bridge |
| `models/`（17个文件） | Megatron模型构型（`model_provider`/layer spec） | GLM5 DSA、Gated Delta Net、learnable softmax、HF attention等自定义注意力/模型spec | Megatron-LM、Tilelang/FlashAttention |
| `rollout_buffer/`（4个文件） | 独立FastAPI服务，训练外运行 | 离线/异步agent轨迹生成队列与Generator插件 | vLLM OpenAI Server、用户agent框架 |

`mbridge`的`Qwen3_5Bridge`（[vime_plugins/mbridge/qwen3_5.py:10-90](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime_plugins/mbridge/qwen3_5.py#L10-L90)）是一个典型例子：它继承`Qwen2MoEBridge`，用`@register_model(["qwen3_5","qwen3_5_moe"])`注册，然后分别声明`embedding`/`decoder.final_layernorm`/`output_layer`的直接映射、注意力层的`linear_qkv`到HF `q_proj/k_proj/v_proj`的拆分映射、MLP的`linear_fc1`到`gate_proj/up_proj`、MoE shared expert的映射等。`vime_plugins/models`则通过Megatron的layer spec把自定义attention替换进模型；`glm5`的DSA由Tilelang内核实现（前向/反向/索引器），`qwen_gdn_backend`选择flash_qla或fla作为Gated Delta Net后端。`rollout_buffer`的路由是`/buffer/write`、`/get_rollout_data`、`/start_rollout`（[buffer.py:259-329](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime_plugins/rollout_buffer/buffer.py#L259-L329)），它用`RolloutBuffer`加`BufferQueue`在进程内缓存rollout数据，`discover_generators`从`generator/`目录发现以`_generator.py`结尾、定义`TASK_TYPE`与`run_rollout`的生成器；这使离线RL/异步agent轨迹生成可以作为一个独立服务跑，不与训练进程共享GPU生命周期。

`tools/`（14个脚本）是训练管线外的离线工具，按用途可以分成三组：

| 类别 | 代表脚本 | 作用 | 与在线状态的关系 |
| --- | --- | --- | --- |
| HF↔Megatron转换 | `convert_hf_to_torch_dist.py`、`convert_torch_dist_to_hf.py`、`convert_torch_dist_to_hf_parallel.py`、`convert_torch_dist_to_hf_bridge.py`、`convert_to_hf.py` | 用`megatron_to_hf/`或Megatron Bridge在torch_dist与HF格式间转换，并支持多进程并行转换 | 读/写离线checkpoint；不持有训练或推理进程状态 |
| 量化与预处理 | `convert_hf_to_fp8.py`、`convert_hf_to_int4.py`、`convert_hf_to_int4_direct.py`、`fp8_cast_bf16.py`、`convert_k2_thinking_int4_to_bf16.py`、`preprocess_gpt_oss.py` | FP8/INT4量化、反量化、GPT-OSS的MXFP4预处理 | 离线修改权重文件；训练/推理侧只消费结果 |
| Trace与性能分析 | `trace_timeline_viewer.py`、`analyze_profile.py`、`profile_rollout.py` | 把trace数据渲染为交互式HTML时间线、分析CUDA kernel/CUDA Graph、远程控制rollout引擎的torch profiler | 读取profiler/trace产物；`profile_rollout`会临时在rollout引擎上开profiler，但不改权重与调度状态 |

这14个脚本不参与在线训练循环，也不持有训练/推理状态；它们的价值在于把"权重格式"和"性能证据"从在线服务里拿出来单独处理。也正因如此，`tools/`里的转换逻辑和`update_weight/hf_weight_iterator_*`里的转换逻辑共享同一套`megatron_to_hf/`注册表与Bridge，而不是各写一份：`convert_torch_dist_to_hf.py`用的是`convert_to_hf`，`HfWeightIteratorDirect`也是；`megatron_to_hf_mode == "bridge"`时两边都走Megatron Bridge。这个共享是vime能同时支持离线转换和在线回传的基础，也意味着新增模型时两类路径要一起验证。

### 7.3 边界：vime自己拥有什么，委托了什么

把前面几节收拢，vime的"自有"与"委托"可以这样划分：

- **vime自有**：Ray placement与GPU编排（含分数GPU预约、colocate/分离选择、训练/推理GPU偏移）；训练与推理之间的offload/onload时序（`torch_memory_saver`的pause/resume、`destroy/reload_process_groups`、vLLM sleep/wake tag）；rollout数据契约（Sample/train_data/rollout_id/loss_mask/rollout_mask_sums）与DP调度（`build_dp_schedule`）；agent协议适配与token级轨迹重建（`vime/agent`）；权重同步的编排、HF命名转换入口、权重版本与IPC/NCCL传输协议；插件注册与工具链。
- **委托上游**：Megatron的TP/PP/CP/EP并行、分布式optimizer、gradient accumulation、checkpoint与模型实现；vLLM的推理引擎、PagedAttention、KV cache、TP/DP/PD、sleep/wake API、vllm-router；`mbridge`/Megatron Bridge的通用参数映射；`torch_memory_saver`的显存暂停；E2B等沙箱与外部agent runtime；HuggingFace tokenizer与chat template。

这个划分解释了几条源码里看起来很"重"的约束：为什么训练侧要把`train_parallel_config`发给RolloutManager（调度要跟Megatron的DP/CP/VPP对齐）；为什么权重同步要先从`TensorBackuper`的CPU备份出发（训练GPU可以已被暂停、通信组可以已被销毁）；为什么colocate模式要分数预约GPU并强制`offload_train/rollout`（Ray调度只是记账，真正分时靠sleep/wake）；为什么`train_async.py`要禁止colocate（流水线重叠与同卡时分复用互斥）。如果换成"训练和推理各占独立GPU"的部署，`UpdateWeightFromDistributed`与vLLM的NCCL传输就接管权重交接，训练侧不需要暂停，rollout也不需要offload；代价是GPU数量翻倍、跨节点权重传输可能成为瓶颈。

## 8. 生命周期结算与验证范围

把一次完整的同步训练循环按阶段展开，可以更直观地看到每个状态在什么时候被谁改写、代价落在哪里：

| 阶段 | 触发点 | 改写的状态 | 代价 |
| --- | --- | --- | --- |
| 初始化 | `create_placement_groups`/`create_rollout_manager`/`create_training_models` | PG、router、vLLM引擎、Megatron模型与optimizer、TensorBackuper各tag | 启动vLLM子进程、加载HF权重、建多份CPU备份、建通信组 |
| Rollout | `rollout_manager.generate` | DataSource队列、GenerateState、vLLM KV cache、agent会话/轨迹、reward | 推理与工具执行；agent轨迹合并与fan-out；按组归一化reward |
| 数据调度 | `generate`返回前`_convert_samples_to_train_data`+`_split_train_data_by_dp` | train_data、rollout_mask_sums、DP分区、micro-batch索引、Box | CPU装箱/KK均衡；尾部rollout裁剪；Ray对象存储 |
| 训练准备 | `actor.train`的`wake_up`/`_get_rollout_data` | torch_memory_saver恢复、Megatron通信组重建、tokens/loss_masks上GPU、CP切片 | GPU显存恢复；D2H/H2D；CP切分 |
| 训练 | `train_actor`/`train` | tag切换（ref/teacher/old_actor）、advantage、梯度、optimizer、指标 | 多次forward；每步全量模型D2H备份；梯度与通信 |
| 保存 | `save_model` | checkpoint目录、可选HF导出 | 全rank写盘；offload模式下需临时wake_up |
| 权重同步 | `update_weights` | TensorBackuper读取、HF转换、IPC/NCCL传输、引擎weight_version、prefix cache | 全模型转换与传输；分桶限制峰值；IPC句柄生命周期 |
| offload/onload | `train`内`sleep`、外层`offload_rollout`/`onload_weights`/`onload_kv` | torch_memory_saver暂停、Megatron进程组销毁、vLLM weights/kv_cache/cuda_graph释放与恢复 | GPU↔CPU/显存回收；组重建；每轮一次 |

这张表收束出三条核心结论。第一，**vime把"训练权重"和"推理权重"的交接做成了显式的数据面而不是共享内存**：`TensorBackuper`的CPU备份是权重同步的源，IPC/NCCL是传输路径，vLLM worker是消费端，因此训练侧的暂停、通信组销毁和模型tag切换都不会直接破坏推理权重。第二，**rollout侧和训练侧的调度参数是双向依赖的**：rollout先启动，但DP/micro-batch调度要等Megatron把`dp_size/cp_size/vpp_size`告诉它；训练侧按Box取数据，却要按rollout侧算好的`micro_batch_indices`来迭代。第三，**很多工程复杂度来自"同一批GPU要分时复用"**：colocate下的分数GPU预约、offload默认值、sleep/wake、进程组销毁重建、权重版本校验，都是为这个约束服务的；改成disaggregated后，省去的是同卡时分复用的offload与重建开销，代价则转移为双倍GPU需求与跨节点权重传输瓶颈。

### 8.1 验证范围

本文为基于`vllm-project/vime`固定commit [`fa0b6e9`](https://github.com/vllm-project/vime/commit/fa0b6e909bfb578d72afc58011348ed902daf2e4)的静态源码走读，未在GPU上启动Ray/vLLM/Megatron端到端运行或复测吞吐与显存，文中引用的行号与接口行为均以该commit为准。

延伸阅读方面，[rlhf/async-rl-training-landscape/readme.md](../async-rl-training-landscape/readme.md)横向比较了16个框架的编排、准入、权重与一致性（含vime的异步模式），本篇聚焦vime单框架的模块与状态边界走读；vime派生自slime，关于slime当前Megatron+SGLang主线可参考[rlhf/slime/code-walk-through/readme.md](../slime/code-walk-through/readme.md)。

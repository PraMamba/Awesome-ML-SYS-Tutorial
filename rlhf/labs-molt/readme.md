# labs-molt：Agent契约、FSDP2与vLLM之间的状态所有权

前阵子我把自己的异步RL读书笔记翻出来，发现上面画满了"rollout"、"trainer"、"buffer"这些方框，却漏掉了一个最要命的问题：一条多轮Agent轨迹在系统里究竟归谁所有。单看框架文档，答案好像是"rollout负责生成，trainer负责训练"，可真正落到代码里，同一段对话会以三种完全不同的形态存在：Agent看到的是消息列表，vLLM看到的是token序列，FSDP2训练时看到的是带mask的next-token张量与另一份权重。只要这三种形态之间有一次重分词、一次模板重写、或者一次版本错位，后面的重要性采样和梯度就全在错误的分布上算。

这也是我盯上Molt的原因。NVIDIA NeMo的`labs-molt`（包名`molt-rl`，`version.txt`为`0.1.8`）把Ray、vLLM与NVIDIA AutoModel/FSDP2编排成一个全异步RL循环，自身不含任何GPU kernel，`molt/`下55个生产文件、14,177行代码（按commit的`git ls-tree`与`wc -l`统计，含空行与注释），足够小，可以顺着真实调用链把"谁持有什么"读清楚。我一开始以为自己要读的是一套编排API，读到[`agents/base.py`里`Trajectory`的18个字段](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L122-L155)、[`_chat_server.py`里`extends`的判定条件](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/_chat_server.py#L278-L291)、以及[`PolicyTrainer.broadcast_to_vllm`的刷新顺序](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L582-L738)之后，才明白它其实是在用一套数据结构强行约束三个进程的所有权边界。

路线如下：

1. 先建立三个概念：token-first轨迹、状态所有权、rollout与train的版本一致性，并解释它们为何是正确性前提。
2. 再把Molt放进来：三-actor运行时、Ray队列、vLLM引擎、FSDP2 worker各自持有哪些状态，以及异步默认为什么产生1步stale。
3. 然后沿源码读Agent契约：`Result` / `Trajectory`、两条Runner路径、loopback chat server、`Trajectory → Experience`。
4. 最后读权重同步与一致性：一次refit的完整交接、四道一致性闸门，以及失败到底在哪里暴露。

照例感谢把Molt写成能一下午读完的工程团队，也感谢群里被我拉着讨论异步RL状态归属的几位大哥。

## 1. 轨迹是一份token账本

### 1.1 文本回路的隐含假设与多轮输入

我最初设想的数据流非常朴素：Agent跑完一局，把最终文本或者消息列表回传给训练侧；训练侧按模型的chat template重新渲染、重新分词，再算一遍logprob做训练。这个方案的优点是接口干净，任何黑盒Agent都能接；它对应的隐含假设是"文本是轨迹的规范表示，token只是它的一个无损编码"。

多轮Agent很快就把这个假设打破了：举一个我用来说明问题的例子（数字是假设的，不是运行结果），假设首轮prompt分词后是1,200个token，接下来三轮模型分别生成300、250、200个动作token，中间两轮工具反馈各40、50个token。整条轨迹最后是1,200 + 300 + 40 + 250 + 50 + 200 = 2,040个token，三个动作区间分别是`(1200, 1500)`、`(1540, 1790)`、`(1840, 2040)`。训练的action mask要从这三个区间生成；每个动作token的rollout logprob和MoE路由也都要按绝对位置与这2,040个位置对齐。如果训练侧把文本再套一次模板，只要模板在两轮之间改写了历史，哪怕只少一个`</think>`、多一个换行，整条token轴就会错位；而错位后的样本不会再"差不多能用"，它在`action_ranges`与`logprobs`长度校验处就被丢掉了。

Molt的代码注释里就写着一个具体触发条件：Qwen3风格的模板在后续user查询到来后，会把上一轮assistant的`<think>`块重新渲染掉，导致"完整文本不再以旧前缀开头"。`_chat_server.py`里`extends`的判定正是为了处理这件事：先看消息列表是不是上一轮的超集，再用`full.startswith(prefix)`确认模板没有改写历史；只要不满足，就把当前轨迹封段，从重渲染后的对话起一个新段，而不是硬拼。下面这段摘自[`molt/agents/_chat_server.py` L278-L291](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/_chat_server.py#L278-L291)：

```python
# molt/agents/_chat_server.py L278-L291
# Does this turn continue the running segment, or did the agent rewrite/shorten the history
# (compaction)? A normal turn only appends (assistant + new user/tool) onto the SAME prefix, so
# its messages extend last_messages; a compaction changes that prefix. Also false on turn 1.
extends = bool(session.trajectories) and messages[: len(session.last_messages)] == session.last_messages
chat, pil_images = _messages_to_chat(state, messages)
full = state.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, **kwargs)
if extends:
    prefix = state.processor.apply_chat_template(chat[:-1], tokenize=False, add_generation_prompt=False, **kwargs)
    # The suffix slice below is only sound when the prior turns render the same in `full` and
    # `prefix`. A template can instead rewrite history in place — e.g. Qwen3 re-renders a prior
    # assistant turn WITHOUT its <think> block once a newer user query follows — and the slice
    # would silently drop or garble this turn's feedback. Treat that like a compaction.
    extends = full.startswith(prefix)
```

这段判定是Molt的Agent契约里最关键的一处工程妥协：它把模板重写历史当成正常输入，承认它会产生新的训练段。**token-first契约**在这里的定义因此可以写得更精确：训练消费的是"vLLM实际生成过的那串token，以及与它们按绝对位置对齐的logprob、动作区间、路由和奖励"；对话只是一个容器，容器会因compaction被切成多段，但每一段的token轴都必须与生成时逐位一致。

### 1.2 三种把轨迹交给训练侧的路线

把"文本回路"当作baseline，再往正确的方向走，会经过一个中间方案，最后落到Molt的TITO（token-in / token-out）路线。三者的差别不在接口风格，而在"哪一层对token轴负责"。

| 路线 | 做法 | 能保证什么 | 最先在哪失效 |
| --- | --- | --- | --- |
| 文本回路 | Agent返回文本，训练侧重新套模板、重新分词 | 接口最松，黑盒Agent零改动 | chat template不round-trip、多轮反馈边界、VLM图像占位符与pixel_values错位 |
| 每轮完整重渲染 | 每轮把完整消息重新模板化并分词，保存最新token序列 | 单轮下token轴可复现 | 历史被模板改写或Agent做context compaction时，前缀不再是之前生成的那个前缀 |
| TITO + 分段 | 把上一轮实际token原样送回，只对新增delta分词；检测到非前缀改写就起新段 | 训练token与生成token逐位相同，多轮、工具、VLM共用一套表示 | 需要loopback chat server、幂等重放、commit-after-generate与段级reward归属 |

这里有一个很容易被忽略的取舍：为什么不让Agent直接返回token ids？因为Molt想接的是`claude code`、`opencode`、`AgentScope`这类已经会用OpenAI/Anthropic SDK的第三方harness，它们只会发HTTP消息，不会把token交出来。Molt的解法是在Agent进程内起一个loopback chat server，把每次OpenAI/Anthropic调用透明地翻译成"客户端渲染 → 精确token → vLLM生成 → 记录token轴"，再把响应编回对应wire format。对Agent来说它只是在调用一个普通聊天端点；对训练来说，服务器替它保住了token轴的所有权。这条路线不是免费的：它要处理客户端重试、Agent压缩历史、模板重写、VLM多模态占位符，以及"生成失败时会话不能留下半成品"这些会话与传输语义，后面3.3节会逐条对着代码看。

### 1.3 状态所有权与版本一致性

一旦承认轨迹是token账本，第二个问题就自然出现了：**这份账本以及账本依赖的模型状态，分别由谁创建、谁持有、谁修改、谁释放？**我把这组问题称为**状态所有权**。它包含两个子问题：跨进程边界时传的是值还是句柄；以及同一个逻辑对象在多个进程里是否允许有多个副本、谁有权刷新这些副本。

Molt对第一个问题的回答是"重张量留在产出地，控制器只拿轻量字段"。一条`Experience`的`sequences`、`attention_mask`、`rollout_log_probs`、`routed_experts`、多模态输入和原始图像会被`offload()`到生成它的runner的Ray object store，控制器只拿到一个`heavy_ref`；只有真正消费该样本的训练rank才在`reload()`里点对点取回。这样控制器做分组、打分、长度均衡时不需要碰图像和token，一批256个会话的截图也不会集中到单个节点。

对第二个问题，最典型的副本是模型权重：训练侧FSDP2持有一份按TP/CP/EP/DP切分的参数与优化器状态，rollout侧每个vLLM worker各持有一份按vLLM拓扑切分的推理权重。两份副本的形状不一定相同，更新方向却只有一个：训练 → 推理。Molt把这个方向上的写操作收拢成一个动作`refit`，并且只允许它通过一个专门的NCCL组完成；rollout侧没有任何反向写训练侧的通路。**版本一致性**说的就是：一批token的rollout logprob是在哪个权重版本下算出来的，训练侧重算它时用的是哪个版本；当两者不同时，系统如何知道偏差有多大、如何修正。

Molt用`vllm_kl`给这个偏差记账：

```text
vllm_kl = masked_mean(rollout_log_probs - old_log_probs)   # molt/models/loss.py L412-L418
```

这里的`old_log_probs`是训练侧在采集时那批权重下重算的logprob，`rollout_log_probs`是vLLM在生成时记下的logprob。在"同一份权重、同一输入、同一温度与采样参数"下，两者应当逐token接近；偏差的负值（取相反数）就是IS校正要消费的log-ratio。举一个只看量级的例子（假设数字）：若某批token的平均`old - rollout`是0.1（即`vllm_kl = -0.1`），对应的几何平均比率`exp(0.1)`约1.105，离默认的`[0.5, 5.0]`过滤带还很远；若升到0.7，比率约2.01；若升到1.7，比率约5.47，就会被`mask`模式过滤掉（反向若`vllm_kl = +0.7`，对应比率`exp(-0.7)`约0.497，已跌破下界0.5）。这个算术换算用来说明为什么"fp32门控、RMSNorm、路由回放、dtype忠实refit"这些看起来吹毛求疵的精度决定，最终会以指数形式放大到IS权重上。`vllm_kl`与`is_filter_ratio`的计算位置见[`molt/models/loss.py` L412-L418](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/loss.py#L412-L418)，阈值与校正模式的构造校验在[L310-L322](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/loss.py#L310-L322)。

由此可以推出本文后面反复用到的四个约束：**token序列必须精确**；**所有per-token附属量必须共享同一条绝对位置轴**；**奖励与完成语义必须以rollout的组/段为单位**；**每个token的权重版本必须可追踪，训练重算与rollout记录的版本差必须能被度量或消除**。Agent契约负责前两条，Experience/组奖励负责第三条，权重同步与IS负责第四条。

## 2. Molt的三张进程图

### 2.1 三-actor运行时：控制器只做装配

Molt的运行时把热路径拆成两个长驻Ray actor，由控制器`RLTrainer`装配。[`RLTrainer.__init__`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rl_trainer.py#L956-L1008)建两条Ray `Queue`（`rollout_queue`承载样本/eval/done载荷，`rollout_slots`承载背压令牌，`maxsize=async_queue_size`）、一个跨actor的`VLLMLock`，先拉起`GenerateSamplesActor`，再在`actor_model_group`非空时拉起继承`BaseRLTrainer`的`TrainingActor`；`fit()`只是并发`ray.get`两个actor的`fit`。控制器自己不搬张量，也不接触vLLM引擎，这一点在`GenerateSamplesActor.__init__`的注释里写得很明确：生成走vllm-router，只有`TrainingActor`碰引擎做pause/refit/resume。

<div align="center">
  <img src="./pics/runtime-state-ownership.svg" alt="labs-molt运行时架构与状态所有权边界：控制面、Rollout放置组、Runner本地Ray Object Store与FSDP2训练放置组之间的数据流、锁控制流与单向权重广播" width="100%">
</div>

图注：Molt的单步运行时与状态所有权边界。实线表示数据流，虚线表示锁与背压令牌控制流，紫色虚线表示训练rank绕过控制面直接从产出runner的Ray Object Store点对点拉取`heavy_ref`，底部红色粗线表示从`Policy rank0`到全体vLLM worker的单向打包权重广播。依据：`rl_trainer.py` L956-L1008、L862-L949；`router.py` L342-L389；`samples_generator.py` L453-L490；`vllm_worker_wrap.py` L47-L97。

### 2.2 状态清单：谁持有什么、跨越边界时是什么形态

把整张图拆成状态表，会比读调用链更直观。下面每一行都能在源码里定位到具体的创建点与释放点。

| 状态 | 创建者 / 持有者 | 生命周期 | 跨边界形式 | 失效或漂移信号 |
| --- | --- | --- | --- | --- |
| 轨迹token序列与per-token附属量 | `AgentRunnerActor`内的`Runner` / `Trajectory` | 一条rollout到`Experience`构造完成 | 在runner上打包成`Experience`，重字段`ray.put` | `logprob_misalign`、`no_action_tokens`、`vlm_truncation`等drop码 |
| 多模态输入与原始图像 | 同上，随`Trajectory`进入`Experience.mm_train_inputs` / `images` | 随重字段卸载到object store | `heavy_ref`句柄 | `vlm_media_unresolved`；图像token被截断时显式drop |
| 组/rollout身份与奖励 | `AgentRunnerActor.run_group`盖`group_id` / `rollout_id`；`SamplesGenerator`过滤 | 到优势计算结束 | 轻量字段随`Experience`进队列 | `incomplete_group`、`dynamic_filter`；组内样本数不齐 |
| 策略/参考/价值模型分片参数与优化器状态 | `PolicyModelActor` / `ReferenceModelActor` / `CriticModelActor`所在Ray worker | 整个训练任务，含checkpoint恢复 | 参数是FSDP2/DTensor分片，不出训练组；refit时按名gather | EP专家非DTensor时refit直接抛错；`loaded 0 of N`警告 |
| vLLM权重副本 | 每个`RolloutRayActor`的`AsyncLLMEngine` worker | 引擎生命周期；每次refit改写 | 由trainer rank0经独立NCCL组广播写入 | `loaded 0 of N`、`weight_update_missing`（opt-in）、`vllm_kl`抬升 |
| vLLM KV / prefix cache | vLLM worker | 请求生命周期；prefix cache跨请求 | 只在vLLM内部，训练侧不可见 | 权重更新后未失效会重放旧策略logits；`reset_prefix_cache`拒绝时只告警 |
| 经验队列与背压令牌 | `RLTrainer`建、`GenerateSamplesActor` / `TrainingActor`消费 | 任务生命周期 | Ray `Queue`的句柄传递 | slot漏还导致永久少一批在途；eval路径漏还则挂死 |
| `VLLMLock` | `RLTrainer`建、生成侧与refit侧共同acquire | 整个训练任务 | Ray actor句柄 | refit中途异常若未在`finally`释放，会卡死trainer与eval |
| 权重同步NCCL组 | `PolicyTrainer._init_vllm_sync_group`在trainer rank0与全体vLLM worker间建 | 整个训练任务 | 无状态PyNccl进程组，不进torch默认组 | 组没建好时refit会在NCCL初始化或广播处报错 |
| 放置组与bundle顺序 | CLI为vLLM建独立PACK组；`RayActorGroup`为FSDP模型建组 | 整个任务 | Ray placement group | GPU超卖时CLI提前报错；bundle索引乱序会让EP/CP跨节点 |

表1：状态所有权清单。行内位置以`molt/trainer/`下的实现为准；详见4.1到4.4的代码引用。

### 2.3 版本时间线：异步默认的1步stale

有了状态清单，就可以回答"版本差是从哪来的"。`RLTrainer`用`rollout_slots`做背压：它预填`async_queue_size`个令牌（默认1），生成侧每轮先`get`一个slot才开始生成，训练侧消费完一批后把slot还回去。关键在还令牌的时机：

下面这段摘自[`molt/trainer/rl_trainer.py` L891-L904](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rl_trainer.py#L891-L904)，是`TrainingActor.fit`里决定slot释放时机的几行：

```python
# molt/trainer/rl_trainer.py L891-L904（TrainingActor.fit 节选）
# Batch consumed => free one token to allow generator to produce next batch.
# --train.force_sync_mode defers this until AFTER train_step (which updates the
# actor and refits vLLM), so the generator waits for the fresh weights before
# producing the next batch -> the next rollout is generated with the same
# weights the trainer recomputes it under (strictly on-policy). This removes the
# 1-step-stale rollout that inflates vllm_kl on routing-sensitive MoE
# checkpoints, at the cost of the generate/train overlap. Default off.
force_sync = getattr(self.args.train, "force_sync_mode", False)
if not force_sync:
    self.rollout_slots.put(global_step, block=True)

status, global_step = self.train_step(rollout_samples, global_step)
if force_sync:
    self.rollout_slots.put(global_step, block=True)
```

默认`force_sync_mode=False`时，slot在`train_step`之前就还给了生成侧。于是当训练侧还在对第N批做`policy_train`与refit时，生成侧已经拿到slot、开始按第N步训练之前的旧权重生产第N+1批。等第N步的refit完成，第N+1批里已经有一部分token是用旧权重生成的，这就是注释里说的"1-step-stale rollout"。把`force_sync_mode`打开，slot改到`train_step`之后才还，生成侧要等refit的新权重才开始下一批，语义变成严格on-policy，代价是丢掉生成与训练的重叠。注意它和`--train.force_on_policy`不是同一个开关：后者在[`NaiveReplayBuffer.setup_dynamic_batch`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/algorithm/replay_buffer.py#L96-L162)里把整个rollout缓冲当成一个optimizer step（并由CLI要求`max_epochs=1`，见[`train_rl_ray.py` L1068-L1073](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L1068-L1073)），避免固定`train.batch_size`把一批数据切成多步；两者解决的是不同层次的版本问题。

还有第三个开关`--train.partial_rollout_enable`：它让生成侧跳过`vllm_lock`，于是`broadcast_to_vllm`可以在请求飞行途中通过vLLM的pause/resume插入一次refit。请求跨过refit后，前导token与尾部token来自不同权重；Molt预留了`off_policy_action_lens`来记录"每个动作区间前导多少个token是stale权重生成的"，并据此把它们从action mask中剔除。但当前HTTP传输路径观测不到请求中途的权重切换边界，[`RouterGenerateClient._generate_inference`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/router.py#L292-L295)一直返回`off_policy_len=0`，所以在这条路径上，partial rollout的stale token实际不是靠mask，而是靠逐token IS校正；CLI在`partial_rollout_enable`且IS开启时会打印一条明确警告说明这一点（[`train_rl_ray.py` L980-L986](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L980-L986)），而在IS关闭且开了异步队列或partial rollout时直接`ValueError`拒绝启动（[L961-L975](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L961-L975)）。

## 3. Agent契约：token-first如何落到代码

### 3.1 `Result`与`Trajectory`：一进一出的两个契约

`molt/agents/`对用户暴露两条互斥的编写路径，但两条路径的返回值是同一个`Result`，累出来的轨迹是同一个`Trajectory`。`Result`镜像Gymnasium的`(observation, reward, terminated, truncated, info)`，再加三个扩展；[`Trajectory`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L122-L155)是trainer直接消费的累积对象，字段名与`samples_generator`构成稳定契约。下面先看[`Result`的定义](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L105-L114)：

```python
# molt/agents/base.py L105-L114（Result）
@dataclass
class Result:
    reward: float | torch.Tensor = 0.0
    observation: str = ""  # next-turn observation text
    terminated: bool = True  # episode finished naturally
    truncated: bool = False  # cut off externally (max turns etc.)
    info: dict = field(default_factory=dict)
    score: float | torch.Tensor | None = None  # defaults to reward at trainer boundary
    images: list | None = None
    sampling_params: object = None
```

`Result.reward`默认为`0.0`，运行时在`StepEnvRunner`中必须能通过`_first_scalar`从tensor/list里取出非`None`标量；`Result.score`可选，缺省时在trainer边界回落到reward，用于动态过滤的计分板。`terminated`与`truncated`决定回合是否继续：框架驱动的`Env`路径里，`step()`默认返回`terminated=True`，也就是单轮任务；多轮任务把它设为`False`并把下一轮观测放进`observation`。`sampling_params`允许单步覆盖下一轮采样，`images`允许下一轮追加图像。

`Trajectory`的字段更多，但可以按四个约束分组来读：`observation_tokens`是token序列本体；`action_ranges`与`off_policy_action_lens`给出动作在token轴上的绝对区间与前导stale长度；`rollout_log_probs`与`routed_experts`是按同一绝对位置对齐的两列附属量；`reward` / `scores` / `truncated` / `extra_logs`是结果与日志；`group_id` / `rollout_id`是组归属。`append_action`与`absorb_routing`则把"追加动作"和"回填MoE路由"拆成两个必须按顺序调用的步骤，见[`molt/agents/base.py` L157-L166](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L157-L166)与[L178-L201](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L178-L201)：

```python
# molt/agents/base.py L157-L166 与 L178-L201（节选）
def append_action(self, action_tokens, action_logprobs=None, off_policy_len=0):
    start = len(self.observation_tokens)
    self.observation_tokens.extend(action_tokens)
    self.action_ranges.append((start, len(self.observation_tokens)))
    self.off_policy_action_lens.append(int(off_policy_len))
    if self.rollout_log_probs is not None:
        self.rollout_log_probs.extend(action_logprobs or [0.0] * len(action_tokens))
    if self.routed_experts is not None:
        # placeholders; absorb_routing() fills them by absolute position (R3)
        self.routed_experts.extend([None] * len(action_tokens))

def absorb_routing(self, request_output):
    gen = getattr(request_output.outputs[0], "routed_experts", None)
    if gen is None:
        return
    prompt = getattr(request_output, "prompt_routed_experts", None)
    routed = (list(prompt) + list(gen)) if prompt is not None else list(gen)
    if self.routed_experts is None:
        self.routed_experts = [None] * len(self.observation_tokens)
    for i in range(min(len(routed), len(self.routed_experts))):
        if self.routed_experts[i] is None:
            # copy: the engine hands back a read-only view under async D2H
            self.routed_experts[i] = routed[i].copy()
```

`append_action`在追加token的同一瞬间记下`(start, end)`，这样`action_ranges`不可能与token轴脱节；`off_policy_action_lens`与`action_ranges`等长同序，供下游构造mask。`absorb_routing`用first-writer-wins把本轮引擎返回的整段路由按绝对位置回填：一个token只保留"第一次生成它那一轮"的专家选择；多轮prefill会覆盖上一轮action的尾token，正好让边界token获得路由。没有捕获到的位置保持`None`，到`samples_generator`再转成`-1`哨兵，训练侧`_SentinelRouterReplay`遇到`-1`就保留live路由。这层"先占位、后回填、不覆盖"的顺序约束，是R3路由回放能在多轮里保持按位置对齐的原因。

### 3.2 两条Runner路径：谁拥有LLM循环

`Env`路径由框架拥有LLM循环：`StepEnvRunner.execute`每回合新建一个env实例，生成一个`rollout_sid`让整条rollout的每轮都路由到同一引擎，然后循环"分词 → 预算检查 → `llm_engine.generate` → `env.step` → append_action → absorb_routing → 分词反馈 → append_feedback"，直到`terminated`或`truncated`。下面这段摘自[`molt/agents/base.py` L383-L420](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/base.py#L383-L420)（节选，省略了中间的action文本解码与Result校验），只保留与token轴相关的部分：

```python
# molt/agents/base.py L383-L420（节选）
request_output, off_policy_len = await llm_engine.generate(
    trajectory.observation_tokens, turn_sp, multi_modal_data=mm_data, session_id=rollout_sid
)
generation = request_output.outputs[0]
action_tokens = generation.token_ids
# ...
action_logprobs = None
if trajectory.rollout_log_probs is not None:
    action_logprobs = _extract_generation_logprobs(action_tokens, generation.logprobs)
trajectory.append_action(action_tokens, action_logprobs, off_policy_len=off_policy_len)
trajectory.absorb_routing(request_output)  # fills routing by absolute position (R3)
```

这里每一步都守着token轴的完整性：`llm_engine.generate`收的是`observation_tokens`本体而不是文本；返回的`generation.token_ids`直接成为动作token；`_extract_generation_logprobs`在vLLM未返回logprob或条目数与token数不符时`raise RuntimeError`（单条dict缺少对应`token_id`时回退为`0.0`，而HTTP路由侧`router.py`在任何条目缺失`"logprob"`字段时直接抛`RuntimeError`）；`append_action`在动作token追加后立刻登记区间；`absorb_routing`必须在其后调用，生成位置才存在。预算检查也在这里：`remaining = max_length - len(observation_tokens) - image_budget`，如果prompt本身在给生成预留`max_tokens or 32`后仍超长，纯文本会从尾部截断，VLM则直接`raise ValueError`，因为截断会破坏image token与`pixel_values`的对齐。回合结束后`finally`里`await env.close()`，把env持有的子进程/VM/浏览器资源与轨迹生命周期解耦，避免异常退出时依赖GC清理。

`ChatAgent`路径则由用户拥有循环：用户可以拿stock的`openai.AsyncOpenAI(base_url=ctx.base_url)`或`anthropic.AsyncAnthropic(base_url=ctx.session_url)`指向会话URL，自己决定怎么多轮、怎么调工具、怎么打分；[`ChatAgentRunner.execute`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/chat_agent.py#L243-L276)只负责建会话、构造`ChatContext`、调用`agent_cls().run(ctx)`、用`stitch_session`返回段列表，并在`finally`里丢弃会话。两条路径共享同一份chat-format数据集，唯一的差别是模板在哪里应用：`Runner.PRERENDER_PROMPT`在`StepEnvRunner`上是`True`（数据集预渲染，因为env要在渲好的首轮后追加原始反馈token），在`ChatAgentRunner`上是`False`（数据集透传消息，chat server用模型自己的模板渲染恰好一次，预渲染会双重模板化并丢图）。

### 3.3 loopback chat server：把HTTP调用变成可训练段

`ChatAgentRunner`首次调用时，在actor自己的事件循环上拉起FastAPI + uvicorn，把`/s/{sid}/v1/chat/completions`与`/s/{sid}/v1/messages`两条路由挂到同一个`ChatServerState`。`_run_turn`的核心是"续接还是新段"的判断，以及"生成成功后才提交"的提交顺序，下面这段摘自[`molt/agents/_chat_server.py` L361-L376](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/agents/_chat_server.py#L361-L376)：

```python
# molt/agents/_chat_server.py L361-L376
# Commit the turn only now that generate succeeded. A failed generate above left the session
# untouched, so the stock client's retry (same messages) re-runs this turn cleanly — no
# double-appended delta, and no half-built segment to trip the extends check / crash on turn 1.
if not extends:
    session.trajectories.append(traj)
else:
    prev_action_text = session.last_response[0] if session.last_response else ""
    traj.append_feedback(prev_action_text, delta_text, delta_ids)
traj.truncated = traj.truncated or finish_reason == "length"
# off_policy_len: leading tokens generated under stale weights when a broadcast landed
# mid-request (per-token IS still corrects them); the transport reports it, same as the step runner.
traj.append_action(action_ids, action_logprobs, off_policy_len=off_policy_len)
# R3: absorb this turn's prefill+gen routing by absolute position (first-writer-wins). The full
# prefill covers the prior action's trailing token too, so the turn-boundary backfills naturally.
traj.absorb_routing(request_output)
session.last_messages, session.last_response = messages, (action_text, finish_reason)
```

这段代码把网络语义和训练语义缝在了一起。`messages == session.last_messages`时直接回放`last_response`，因为stock客户端在权重广播导致响应丢失后会拿相同messages重试；如果不做幂等，重试会把同一个动作记录两次。续接时先算出`delta_text`并分词，但只把`gen_tokens = observation_tokens + delta_ids`送给vLLM，等生成成功后才`append_feedback` + `append_action`；如果生成失败，会话原样不动，客户端重试会从同一前缀干净重跑。新段（回合开始或compaction后）则把完整prompt重新渲染并分词，`remaining <= 0`时直接返回空回复并标记length，让`stitch_session`丢弃空轨迹。

这里的一切都服务于同一个不变量：Agent侧每一次HTTP调用所看到的token序列，和训练侧最终消费的`observation_tokens`是同一串。服务器不需要知道Agent的内部状态，只需要在请求进来时判断它是否续接上一段；判断失败时宁可封段，也不把两个不同前缀拼进同一段。

### 3.4 从Trajectory到Experience：把token轴折成训练张量

`AgentRunnerActor.run_group`在产出runner上调用`SamplesGenerator._process_response_into_experience`，把每条`Trajectory`转成`Experience`。这一步做了几件与token轴直接相关的事：VLM截断安全检查、next-token位移、action mask构造、R3路由的`-1`/int16哨兵，以及`rollout_log_probs`长度校验。下面这段摘自[`molt/trainer/rollout/samples_generator.py` L546-L567](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/samples_generator.py#L546-L567)，展示next-token位移与两个drop分支：

```python
# molt/trainer/rollout/samples_generator.py L546-L567（节选）
# Step-axis tensors align with next-token logprobs: token position k is predicted from position
# k-1, so we drop token position 0. Multi-turn environment/tool feedback stays on this dense
# axis with mask=False.
action_mask = action_token_mask[step_slice].to("cpu")
raw_rollout_log_probs = response.rollout_log_probs
if raw_rollout_log_probs is not None:
    if len(raw_rollout_log_probs) != len(trajectory_tokens):
        logger.warning(...)
        return None, "logprob_misalign"
    rollout_log_probs = torch.tensor(raw_rollout_log_probs[step_slice]).to("cpu")
else:
    rollout_log_probs = None

# Number of generated action tokens (multi-turn observation gaps don't count).
response_length = int(action_mask.sum().item())
if response_length == 0:
    logger.warning("Skipping rollout response with no trainable action tokens.")
    return None, "no_action_tokens"
```

`step_slice = slice(1, truncate_length)`把token轴右移一位，因为位置`k-1`的logits预测位置`k`；动作token的mask和rollout logprob都取同一个slice，于是训练张量的第`t`列同时对应"`sequences`的位置`t+1`"与"rollout logprob的位置`t+1`"。`action_mask`不只是一串连续的True，而是由`action_ranges`逐段填成，段与段之间的工具反馈保持False；`off_policy_lens`非零时还会把每段前导token留False，让它们既没有梯度也不进token-mean分母。VLM的截断检查发生在更前面：若`mm_train_inputs`非空且轨迹超长，只要被截掉的尾部含media token，就整条drop，否则视觉编码器的scatter会与full-size的`pixel_values`错位；media id无法从tokenizer解析时也保守drop。两种reason分别是`vlm_truncation`与`vlm_media_unresolved`。

R3路由在这里做三件事：把每token的`[L, K]`行按`(T, L, K)`叠起来；未捕获路由的位置（多模态未路由位、反馈位、尾token）填`-1`哨兵；用`int16`而不是引擎返回的`uint8`，因为训练侧CP padding也会用`-1`哨兵，`uint8`下`-1`会回绕成255，对专家数小于256的模型直接越界。最后`permute(1, 2, 0)`成`(1, L, K, T)`，与`sequences`的token轴对齐。对应的构造在[`samples_generator.py` L591-L607](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/samples_generator.py#L591-L607)：

```python
# molt/trainer/rollout/samples_generator.py L591-L607（节选）
# Positions with no captured rollout routing (a multimodal prompt the engine didn't
# route, feedback, the trailing token) get a -1 sentinel: the training forward keeps its
# own natural routing there (RouterReplay). Zeros would instead force those tokens to
# expert 0 and corrupt the forward.
sentinel = np.full(row_shape, -1, dtype=np.int16)
rows = [r if r is not None else sentinel for r in response.routed_experts]
# int16, not the engine's uint8: the training side pads the CP tail with the -1
# sentinel, which on uint8 wraps to 255 and (for models with <256 experts, e.g. omni3's
# 128) indexes out of bounds -> device-side assert in the router gather.
arr = np.stack(rows).astype(np.int16)[:truncate_length]  # (T, L, K), aligned with sequences
routed_experts = torch.from_numpy(arr).permute(1, 2, 0).contiguous().unsqueeze(0)  # (1, L, K, T)
```

把1.1节的假设多轮轨迹、本节的`step_slice` / `routed_experts`变换以及2.3节的slot释放策略叠到一张图里，可以看到Molt守护的两条核心不变量（空间上的token轴对齐与时间上的权重版本对齐）：

<div align="center">
  <img src="./pics/token-axis-and-version-timeline.svg" alt="TITO多轮轨迹的张量、Mask与R3路由轴对齐及Slot释放时机与Partial Rollout决定的Rollout与Train版本时间线" width="100%">
</div>

图注：上带展示`observation_tokens`、`action_ranges`、`action_token_mask`、右移一位后的`step_slice`以及`int16`哨兵版`routed_experts`如何在同一绝对位置轴上对齐；下带对比`force_sync_mode=False`、`force_sync_mode=True`与`partial_rollout_enable=True`三种调度下的权重版本演进与一致性后果。依据：`samples_generator.py` L546-L607；`rl_trainer.py` L891-L904；`router.py` L292-L295；`models/base.py` L452-L486。

调度侧采用"一条rollout一次分发"的策略：`_dispatch_to_agent_runners`对每个prompt的`n_samples`条rollout逐条轮转落到runner，每条调用`run_group(..., n_samples=1, group_id=group_id)`，再用一个`_gather_group`把同组结果拼回一个`ref`，使组级过滤与统计仍然以prompt组为单位。这样改的原因写在函数docstring里：runner的事件循环被它所有在飞rollout共享，打分、图像处理和阻塞工具调用都在进程内跑，把一个prompt的N条rollout拆到N个runner上比堆在同一个runner上更不容易互相饿死。这个改动的核心在[`samples_generator.py` L477-L490](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/samples_generator.py#L477-L490)：

```python
# molt/trainer/rollout/samples_generator.py L477-L490
refs = []
for prompt, label, img, tool in zip(prompts, labels, images, tools):
    group_id = uuid4().hex
    parts = []
    for _ in range(n_samples):
        actor = self.agent_runners[self._rr % len(self.agent_runners)]
        self._rr += 1
        parts.append(
            actor.run_group.remote(
                prompt, label, img, sampling_params, truncate_length, 1, tools=tool, group_id=group_id
            )
        )
    refs.append(_gather_group.remote(*parts))
return refs
```

过滤与训练批的整除性落在`_filter_group`里，它在`dynamic_filtering and group_samples`的门控下做两件事：按`rollout_ids`去重后检查组内rollout数是否达到`n_samples`，不足则整组丢弃并记`incomplete_group`；再按`dynamic_filtering_range`的开区间判断组均值reward，全对或全错的均匀组记`dynamic_filter`丢弃。这个门控默认是关的（CLI里`--algo.dynamic_filtering_enable`的默认值为`False`），所以"完整组校验"与DAPO过滤只在显式开启时生效；不开时，缺响应的组也会原样进批。相关测试里可以看到这些分支的精确语义：`tests/unit/test_samples_generator.py`、`test_router.py`与`test_chat_server.py`覆盖了凑满即返、池跨调用持久、warm-resume、DAPO回填、幂等重放与重试清理等路径。

### 3.5 契约违约的暴露点

Agent契约的价值在于"错得早、错得响"，下面这些点都对应源码里的显式失败或降级路径：

| 违约情形 | 暴露位置 | 行为 |
| --- | --- | --- |
| `Env.step` / `ChatAgent.run`返回的不是`Result` | `base.py` L404-L405、`chat_agent.py` L272-L273 | 抛`TypeError` |
| `Result.reward`经`_first_scalar`解析为`None` | `base.py` L407-L409 | 抛`ValueError` |
| vLLM未返回logprob、条目数不符，或HTTP响应缺`"logprob"`字段 | `base.py` L84-L96、`router.py` L273-L278 | `base.py`在`None`或长度不符时抛`RuntimeError`（单条dict缺`token_id`回退`0.0`）；`router.py`对缺`"logprob"`严格抛`RuntimeError` |
| 首轮prompt超`max_initial_length`且带图 | `base.py` L340-L346 | 抛`ValueError`（截断会破坏图像对齐） |
| `action_ranges`越界 | `samples_generator.py` L52-L54 | 抛`ValueError` |
| 轨迹为空 / 无动作token / 长度不对齐 | `samples_generator.py` L506-L509、L565-L567、L552-L558 | 返回drop码，由上层计数 |
| VLM截断会切掉图像token | `samples_generator.py` L515-L531 | drop `vlm_truncation`；media id不可解析则`vlm_media_unresolved` |
| 组缺响应 | `samples_generator.py` L386-L391 | 仅在开启动态过滤时drop `incomplete_group` |
| 异步/partial rollout但未开IS | [`molt/cli/train_rl_ray.py` L961-L975](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L961-L975) | 启动时`ValueError` |

表2：Agent契约的失败暴露点。这里的行号均以`07ddf03`的`molt/`源码为准。

## 4. 状态所有权：FSDP2、vLLM与Ray worker各自持有什么

### 4.1 FSDP2侧：分片参数、优化器与"消费时才取重张量"

训练侧的FSDP2包裹在`AutoModel.from_pretrained`里通过`strategy.distributed_config`完成，`FsdpStrategy`则负责构造配置与双网格，并驱动训练步。它把`MixedPrecisionPolicy`设成"参数/前向用请求dtype、reduce-scatter用fp32"，同时在`FSDP2Config`里把`defer_fsdp_grad_sync`固定为`False`，让每个micro-batch都把梯度reduce-scatter进`.grad`，累积窗口靠推迟`optimizer_step`而不是跳过梯度同步；这样梯度始终物化，裁剪与日志才拿得到完整梯度。配置构造与训练步分别见[`strategy.py` L212-L241](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/fsdp/strategy.py#L212-L241)与[L389-L481](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/fsdp/strategy.py#L389-L481)。

在`backward`中，`cp_size > 1`时主损失不再显式乘以`cp_size`，因为AutoModel的CP sharder在`gather_token_tensor`反向会对各CP rank求和，FSDP再按`dp_cp`求平均，两者正好抵消；需要乘`cp_size`的只有未经过gather的MoE aux loss（`MoEAuxLossAutoScaler.main_loss_backward_scale = cp_size / max(1, accumulated_gradient)`）。[`tests/unit/test_sft_trainer.py` L229-L250](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/tests/unit/test_sft_trainer.py#L229-L250)的用例`test_backward_does_not_scale_main_loss_by_cp_size`也直接锁定了这一点。

权重与经验的所有权通过懒加载接在一起。[`Experience.offload()`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/algorithm/experience.py#L141-L162)把重字段`ray.put`到产出runner的object store，控制器只看到`heavy_ref`；真正消费的rank在`forward` / `append`里`reload()`。`RemoteExperienceMaker._dispatch_forward`用`async_run_method_batch`把样本分块；[`RayActorGroup.async_run_method_batch`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/actor_group.py#L283-L344)会先校验各rank分到的样本数能否被`effective_actors = num_actors // duplicate_actors`整除，余数不为零直接报错，因为每次forward都是一次FSDP all-gather，不同rank的前向次数不等会让多出一项的rank死锁。这个fail-loud的选择，比让训练挂到600秒NCCL看门狗再超时要好诊断得多。

参考模型是一个容易漏掉的版本锚点。[`ReferenceModelActor.init_model_from_pretrained`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/actor_group.py#L126-L147)显式传`use_fp32_master_weights=True`，并关闭激活检查点；注释说明如果参考模型走bf16主权重，step-0的KL就会非零，因为参考与actor走了不同的数值路径。参考模型只做`no_grad`前向，把`action_log_probs`搬回CPU，供`ExperienceMaker`算`base_action_log_probs`。价值模型（只在使用`gae`时存在）有独立的Ray group、优化器与value head；它的标量值头不被FSDP的reduce覆盖，所以在optimizer step前要手动做一次DP/CP平均。这些都属于"状态跟着模型走，不跟着控制器走"的同一条设计原则。

### 4.2 vLLM侧：权重副本与KV cache

推理侧的每个`RolloutRayActor`持有一个`vllm.AsyncLLMEngine`，并用`worker_extension_cls="molt.trainer.vllm.vllm_worker_wrap.WorkerWrap"`把`WorkerWrap`挂进每个vLLM worker进程。[`create_vllm_engines`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_engine.py#L267-L430)负责拓扑与放置：`uni`只支持单卡，`DP>1`必须走`mp`（因为ray的DP后端会自建放置组，和Molt预建的PACK组相撞），`PP>1`必须走`ray`，`DP>1`与`PP>1`互斥；引擎的GPU用独立于FSDP模型的放置组，只预留GPU，不钉CPU。`serve_openai`在引擎actor自己的事件循环上挂uvicorn起OpenAI API，随后`create_vllm_router`在前面加一层vllm-router（`VllmRouterActor`通过[`_free_port`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/router.py#L54-L83)从内核动态申请空闲端口），默认`consistent_hash`按`x-session-id`把同一条rollout的render与generate、以及多轮各轮固定到同一引擎，换取多模态特征解析位置一致与（开prefix caching时）KV前缀温热；消费端的`AgentRunnerActor`则用不设总超时与连接上限的`aiohttp`会话（`timeout=ClientTimeout(total=None)`、`limit=0`），对4xx立即报错、对5xx与连接错误线性退避重试（[`router.py` L231-L250](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/router.py#L231-L250)、[L332-L336](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/router.py#L332-L336)）。

vLLM侧的权重只有训练侧能改写，KV cache则是vLLM自己的内部状态。Molt对它的约束是：权重广播后，如果开了prefix caching，就必须调用`reset_prefix_cache`，否则旧权重生成的KV会被重放，rollout logprob直接污染。默认`enable_prefix_caching=False`，用户验证logprob对齐后再opt-in；[`reset_prefix_cache`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_engine.py#L245-L264)还会在vLLM API支持时传入`reset_running_requests=True` / `reset_connector=True`，因为`pause_generation(mode="keep")`会保留在途请求，普通reset不会清掉它们已持有的块，请求结束后这些旧KV又会回到prefix cache。如果vLLM返回`False`或API不支持，代码只打印`[refit] WARNING`，不会让训练失败；这是一个明确的观测边界。

同样属于"推理参数也必须对齐"的还有`logprobs_mode`与采样参数转发。vLLM V1默认从原始logits（温度/惩罚缩放前）算logprob，而actor重算时用rollout温度，温度不等于1时会差一个温度因子；因此[`create_vllm_engines`的默认值`logprobs_mode="processed_logprobs"`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_engine.py#L276-L284)，CLI只在IS开启时传这个值，IS关闭时传`None`回退vLLM原生行为。路由侧[`_inference_sampling_params`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rollout/router.py#L120-L156)则把`top_k`、惩罚项与`min_p`一律显式下发，因为任何省略的字段都会被服务端用checkpoint的`generation_config`静默填充，使rollout采样偏离训练配置；`top_p<1`且开启IS时CLI直接拒绝（[`train_rl_ray.py` L988-L995](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L988-L995)），因为vLLM在top-p之后重归一化logprob，训练侧却在全词表上重算，二者会差一个`-log(kept mass)`。

### 4.3 一次refit的完整交接

把权重从FSDP2分片送到vLLM worker，是整篇文章里状态所有权切换最密集的地方。`TrainingActor.broadcast_to_vllm`负责编排：先acquire `VLLMLock`，再依次`pause_generation`、调用基类的`broadcast_to_vllm`、在prefix caching开启时`reset_prefix_cache`、最后`resume_generation`；锁释放在`finally`，并把`broadcast_lock_wait`与`broadcast_transfer`分开计时，避免把等锁的墙钟误当成NCCL传输成本。下面这段摘自[`molt/trainer/rl_trainer.py` L931-L949](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rl_trainer.py#L931-L949)：

```python
# molt/trainer/rl_trainer.py L931-L949
def broadcast_to_vllm(self):
    _t0 = time.time()
    ray.get(self.vllm_lock.acquire.remote())
    self._broadcast_lock_wait_s = time.time() - _t0
    _t0 = time.time()
    try:
        batch_vllm_engine_call(self.vllm_engines, "pause_generation")
        super().broadcast_to_vllm()
        if self._prefix_caching_enabled:
            batch_vllm_engine_call(self.vllm_engines, "reset_prefix_cache")
        batch_vllm_engine_call(self.vllm_engines, "resume_generation")
    finally:
        ray.get(self.vllm_lock.release.remote())
        self._broadcast_transfer_s = time.time() - _t0
```

真正的发送侧在[`PolicyTrainer.broadcast_to_vllm`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L582-L738)。它先遍历`model.state_dict()`的每个条目（不按`named_parameters`的`requires_grad`预过滤，因为state_dict的FQN与参数命名不同，早先按named_parameters过滤会把几乎所有训练权重跳过，vLLM一直停在base checkpoint），跳过非张量与TE的`_extra_state`；然后在`ep_size>1`且名字含`expert`时检查参数必须是`DTensor`，否则只广播rank0的专家切片；接着每个rank都参与[`gather_full_param`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/fsdp/refit.py#L33-L48)（DTensor的`.full_tensor()`一次收全FSDP+TP/EP分片），非rank0 gather完就丢弃；rank0经`state_dict_adapter`把AutoModel名转成HF名，再按原生dtype累积到缓冲区，超过阈值先flush。下面这段摘自[`policy_actor.py` L618-L629](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L618-L629)与[L700-L711](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L700-L711)：

```python
# molt/trainer/workers/policy_actor.py L618-L629（flush）与 L700-L711（阈值判定）
def _flush():
    nonlocal pending_bytes
    if not pending_metas:
        return
    refs = [engine.update_weights_packed.remote(pending_metas) for engine in self.vllm_engines]
    flat = torch.cat([t.view(torch.uint8).view(-1) for t in pending_tensors], dim=0)
    self._model_update_group.broadcast(flat, src=0, stream=torch.cuda.current_stream())
    ray.get(refs)
    del flat
    pending_metas.clear()
    pending_tensors.clear()
    pending_bytes = 0

# ...
nbytes = hf_weight.numel() * hf_weight.element_size()
# slime's `_chunk_by_size`: flush the accumulated batch BEFORE adding a
# weight that would take it to/over the buffer size, so each broadcast
# buffer stays bounded (an oversized lone tensor forms its own batch).
if pending_bytes and pending_bytes + nbytes >= packed_threshold_bytes:
    _flush()
pending_metas.append((hf_name, hf_weight.dtype, tuple(hf_weight.shape)))
pending_tensors.append(hf_weight)
pending_bytes += nbytes
```

这里有三处关键的所有权决策，分别是打包广播、dtype忠实与接受权。第一，**打包广播**：把成千上万次per-tensor的RPC + broadcast合成几十次`~512MiB`的`uint8` buffer广播；`packed_threshold_bytes = 512 * 1024**2`。为什么不是1GiB，注释给出的理由是vLLM跑在`gpu_memory_utilization` 0.9到0.95附近，接收端每次都要`torch.empty(sum(sizes))`一块连续显存，1GiB会导致引擎OOM；为什么不是逐张量广播，因为refit的瓶颈是锁等待与调度，512MiB级大广播能把RPC次数压到可接受范围。第二，**dtype忠实**：每个`meta`自带发送时的`dtype`与`shape`，接收端按`dtype.itemsize`算字节数，再`view(dtype).view(*shape)`还原成发送dtype；不在这里断言统一dtype，是因为fp32路由门必须保持fp32往返，强制降bf16会破坏MoE路由。第三，**谁决定收哪些权重**：发送侧不预过滤，接收侧vLLM的`load_weights`按名匹配，匹配不到就忽略；因此"哪些权重最终被vLLM接受"的决定权在vLLM侧，这也是为什么代码只在`load_weights`返回空集时打印`loaded 0 of N`警告，而不是逐名对比发送名与vLLM内部名（vLLM会剥`model.`前缀并融合qkv/gate_up，逐名比对会误报）。可选的`--train.check_weight_update_equal`才会武装逐名覆盖检查，并在结束时报告哪些vLLM参数没有被广播覆盖；默认关闭，所以"部分权重静默陈旧"是这套设计里一个已知的观测盲区。

接收侧[`WorkerWrap.update_weights_packed`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_worker_wrap.py#L47-L97)的职责正好是发送侧的逆操作：按`metas`算大小、分配`uint8` buffer、`broadcast(src=0)`一次收完、按`sizes`切分并重新解释dtype，再交给`model_runner.model.load_weights(weights=weights)`；`load_weights`内部用`param.data.copy_()`把每个张量cast到vLLM参数自己的目标dtype。覆盖检查的已加载名集合在`reset_weight_update_check`之后开始累积，`weight_update_missing`返回本worker未被刷新的浮点参数名并取各worker的交集。这段接收逻辑见[`vllm_worker_wrap.py` L68-L95](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_worker_wrap.py#L68-L95)：

```python
# molt/trainer/vllm/vllm_worker_wrap.py L68-L95（节选）
sizes = [math.prod(shape) * dtype.itemsize for _, dtype, shape in metas]

buf = torch.empty(sum(sizes), dtype=torch.uint8, device="cuda")
self._model_update_group.broadcast(buf, src=0, stream=torch.cuda.current_stream())

weights = [
    (name, part.view(dtype).view(*shape)) for (name, dtype, shape), part in zip(metas, buf.split(sizes))
]
loaded = self.model_runner.model.load_weights(weights=weights)
if getattr(self, "_weight_update_loaded", None) is not None and loaded:
    self._weight_update_loaded.update(loaded)
if loaded is not None and len(loaded) == 0 and weights:
    print(
        f"[refit] WARNING: vLLM loaded 0 of {len(weights)} refit weights in a flush "
        f"(names unrecognized -> dropped, rollout stays stale); sample sent: "
        f"{[name for name, _ in weights][:10]}",
        flush=True,
    )
del buf
```

同步组的形状也值得记一笔：[`_init_vllm_sync_group`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L142-L186)只在有vLLM引擎且`torch.distributed.get_rank()==0`时调用，`world_size = num_engines * (TP*PP*DP) + 1`，引擎i的worker偏移是`i * engine_world + 1`，trainer rank0占rank 0。每个vLLM worker GPU恰好一个同步rank，NCCL组是无状态的PyNccl组，不干扰vLLM自己的进程组；trainer其余rank只参与`gather_full_param`这个集合通信，不持有同步组。换句话说，**权重副本的写入是rank0的单点广播**，但读取分片参数仍然需要全体训练rank参与gather，这是一个"发送集中、收集分布"的不对称设计。

<div align="center">
  <img src="./pics/refit-handover-timeline.svg" alt="一次Refit权重同步的阶段与角色泳道交接时序及无状态PyNccl sync_group的Rank编号布局" width="100%">
</div>

图注：一次refit的阶段交接时序与`sync_group`布局。实际发送侧会先对每个engine发`update_weights_packed.remote(metas)`再广播；接收端在广播返回后才完成`load_weights`，随后`ray.get(refs)`等各引擎确认。依据：[`policy_actor.py` L582-L738](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/workers/policy_actor.py#L582-L738)、[`vllm_worker_wrap.py` L47-L97](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_worker_wrap.py#L47-L97)、[`rl_trainer.py` L931-L949](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rl_trainer.py#L931-L949)、[`vllm_engine.py` L239-L265](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/vllm/vllm_engine.py#L239-L265)。

### 4.4 版本一致性的四道闸门

到这里，可以把"让rollout与训练算出同一个logprob"拆成四道闸门，它们分别对应四类互不替代的偏差来源。

第一道是**让两侧算同一个函数**。Molt在[`BaseModel.__init__`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/base.py#L403-L411)里把MoE路由门强制为fp32（`MOLT_GATE_PRECISION`，默认`float32`）、RMSNorm默认`torch_fp32`、无条件禁用TE融合RoPE；[`_forward_backbone`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/base.py#L760-L786)里明确不加forward级`torch.autocast`，因为额外autocast会把已经fp32的门压回bf16，导致top-k路由翻转、推高`vllm_kl`。这些设置的共同指向是让训练前向的数值路径尽量靠近vLLM的推理路径；它们不保证位一致，但把最敏感的离散决策（MoE top-k）固定住。

第二道是**把rollout的路由回放给训练**。R3在初始化时给每个带`router_replay`属性的MoE门挂[`_SentinelRouterReplay`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/base.py#L452-L486)，并在`_forward_backbone`里用`RouterReplay.replay(targets)`包住模型调用；`targets`由`_build_routing_targets`把rollout的`(B, vLLM layers, topk, S)`重排成每个门在本rank前向顺序下看到的`(num_tokens, topk)`，无捕获处填`-1`。之所以需要`_SentinelRouterReplay`而不是直接用上游`RouterReplay`，是因为上游会原样返回`-1`，`torch.gather`不接受负索引，会在device端assert；子类用`torch.where(result >= 0, result, indices)`在哨兵处保留live选择。回放上下文还要挂到调用方的`cp_context_stack`上，否则激活检查点反向重算时回放已经退出，重算会改用live路由并与前向不一致，触发`CheckpointError`。这条链路解释了为什么R3与partial rollout、MTP互斥：前者在抢占时会丢掉已捕获路由，后者会让引擎的routed-experts捕获错位。

第三道是**把残余偏差定价**。[`PolicyLoss.forward`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/loss.py#L324-L445)在`is_correction_level != "off"`时算`is_log_ratio = old_log_probs - rollout_log_probs`，按`token`/`seq`/`geo`聚合成单位比率，再用`mask`/`clip`/`trunc`门控；`mask`丢弃出界单元，`clip`夹进`[low, high]`，`trunc`只夹上尾。默认阈值`[0.5, 5.0]`，默认水平`off`、模式`mask`。同一段代码还计算`vllm_kl = masked_mean(rollout_log_probs - old_log_probs)`和`is_filter_ratio`；当`is_filter_ratio >= 0.999`时[`policy_train`](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/trainer/rl_trainer.py#L451-L460)会打印一条很醒目的warning，直接把"vLLM重要性采样过滤器丢掉了几乎全部序列、本步策略梯度为零"以及"MoE检查是否忘了`--train.routing_replay`"写进日志。这条warning是整套一致性机制里最重要的可观测信号之一，虽然它不中断训练。下面这段摘自[`molt/models/loss.py` L362-L373](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/loss.py#L362-L373)与[L403-L418](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/models/loss.py#L403-L418)：

```python
# molt/models/loss.py L362-L373 与 L403-L418（节选）
if self.is_correction_level != "off":
    if rollout_log_probs is None:
        raise ValueError("rollout_log_probs is required when IS correction is enabled")
    low, high = self.is_correction_threshold
    # per-token off-policy log-ratio  log(pi_train / pi_rollout)
    is_log_ratio = torch.nan_to_num(
        old_log_probs.float() - rollout_log_probs.float(),
        nan=0.0,
        posinf=log_ratio_limit,
        neginf=-log_ratio_limit,
    ).clamp(min=-log_ratio_limit, max=log_ratio_limit)
    token_ratio = torch.exp(is_log_ratio).detach()
    # ...
    loss = coef * loss
    vllm_logprob_diff = torch.nan_to_num(
        rollout_log_probs.float() - old_log_probs.float(),
        nan=0.0,
        posinf=log_ratio_limit,
        neginf=-log_ratio_limit,
    )
    vllm_kl = masked_mean(vllm_logprob_diff, action_mask, dim=None)
```

第四道是**用调度把版本差压到可接受范围**。`force_sync_mode`决定slot在refit前还是后释放；`force_on_policy`把整个rollout缓冲当成一个optimizer step；prefix cache默认关闭并在refit后失效；`partial_rollout_enable`与R3 / MTP的互斥在CLI里直接拒绝启动。这几条是不同场景下的显式语义选择：要严格on-policy就打开`force_sync_mode`并关闭partial rollout；要重叠就得接受stale token，并打开IS来定价；要R3就得放弃partial rollout与投机解码。CLI在启动阶段就把这些组合校验完（[`train_rl_ray.py` L961-L1033](https://github.com/NVIDIA-NeMo/labs-molt/blob/07ddf03faa8c202bfb8673e1cb72a99e864ef650/molt/cli/train_rl_ray.py#L961-L1033)），避免跑到一半才发现组合不合法。

### 4.5 一致性故障的暴露点

把前面的机制按"出问题时用户能看到什么"重新排一遍，会比按模块排更有用：

| 症状 / 故障 | 最可能的归属 | 第一处暴露 | 当前是否静默 |
| --- | --- | --- | --- |
| rollout与训练logprob持续偏离、`vllm_kl`抬升 | 路由翻转、dtype降精、漏`reset_prefix_cache` | 梯度/`vllm_kl`指标；若`is_filter_ratio≥0.999`则trainer warning | 部分静默：`vllm_kl`仅在IS开启时才有值 |
| 某次refit后rollout权重陈旧 | vLLM未识别权重名、部分权重未刷新 | `loaded 0 of N`只覆盖全丢；逐名缺失要开`--train.check_weight_update_equal` | 部分静默（部分丢弃不告警） |
| prefix cache复用旧策略KV | 权重更新后未重置或vLLM拒绝重置 | `reset_prefix_cache`拒绝时打印`[refit] WARNING` | 不抛错，仅告警 |
| 训练步梯度恒零 | rollout/train前向不一致导致IS过滤 | `is_filter_ratio≥0.999` warning | 不中断，只warning |
| 组内样本数不齐导致DP前向不均 | 缺响应组、drop后未回填 | 开启动态过滤时`incomplete_group` drop；未开启时可能在分块处报错 | 依赖配置 |
| 轨迹无法训练 | 空token、无动作token、logprob错位、VLM截断 | `rollout/dropped/<reason>`指标 | 静默drop，计数可见 |
| EP专家只广播了rank0切片 | TE GroupedLinear专家不是DTensor | refit时`RuntimeError` | 显式失败 |
| 单步/多步训练挂死 | `RayActorGroup`分块余数不整除 | 分块前`ValueError` | 显式失败 |
| 权重同步与rollout互相等锁 | `VLLMLock`未释放、partial rollout与eval抢锁 | 锁等待计时、eval/训练停滞 | 依赖日志，无超时 |
| 训练侧改了fp32门但没改回 | `MOLT_GATE_PRECISION`被显式覆盖 | 无运行时门控，只在`vllm_kl`上体现 | 静默 |

表3：一致性相关故障的暴露位置。这里的"静默"指不会抛异常、也不会自动回滚，只能靠指标或人工检查发现。

## 5. 验证范围与延伸阅读

本文的结论来自`07ddf03faa8c202bfb8673e1cb72a99e864ef650`的静态源码走读；未执行GPU、Ray、vLLM或FSDP2的端到端训练，因此不报告吞吐、显存、收敛或`vllm_kl`的实测值，文中用于说明量级的token数与比率换算均为假设算术，512MiB阈值来自源码常量。在同基线下，两组纯CPU单测（`tests/unit/test_policy_loss.py`、`test_routing_replay.py`、`test_samples_generator.py`、`test_router.py`、`test_chat_server.py`、`test_refit_tied_lm_head.py`、`test_refit_weight_check.py`共104项，以及`test_agents_base.py`、`test_geo3k_agent.py`、`test_experience.py`、`test_global_token_loss.py`、`test_train_rl_ray.py`共18项）覆盖了损失、路由回放、经验构造、Router、chat server与refit辅助逻辑；`workers/`的放置、分块、三-actor编排与真实refit仍需集群运行验证。

横向的异步训练对比已经由[16个开源RL框架的异步训练基础设施横向调研](../async-rl-training-landscape/readme.md)在编排、准入、权重回传与一致性四个维度做过，这篇沿Molt的模块走读，重点放在Agent契约与跨切面状态和版本一致性；训练后端本身的FSDP2细节可以看[支持FSDP2作为slime训练后端](../slime/fsdp/readme.md)与[五个训练框架的逐方法横向调研](../training-backend-landscape/readme.md)；如果更关心"如何把现成agent harness接到RL"，而不是Molt这套自带`Env` / `ChatAgent`的契约，[Agent Harness如何接入RL](../agent-harness-rl/readme.md)已经把两种所有权与三种集成边界拆得更细。至于训推不一致的算法侧解法（TIS/MIS与kernel对齐），[Let Speed Be With Stability](../slime/mismatch/blog-cn.md)可作延伸阅读（该文在目录中标注为未完成，不作为本文事实来源）。

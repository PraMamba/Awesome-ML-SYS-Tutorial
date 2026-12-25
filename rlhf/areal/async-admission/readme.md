# AReaL的staleness、软暂停与解耦损失：旧数据如何变成可定价的梯度方差

我起初以为异步RL的难点只是把`max_head_offpolicyness`调大：让rollout多跑几步，训练端按版本收数据，旧了就丢掉，似乎就完事了。真正翻到AReaL的源码里，才发现这个直觉在三个地方同时失效：`StalenessManager`根本没有"逐样本查版本、超龄就拒绝"的分支；`max_head_offpolicyness`的配置help写着"will not be accepted"，落地成的却是一个容量预算；而真正处理旧数据的代码在损失函数里，它把"旧"拆成了"行为策略与近端策略差多远"和"近端策略与当前策略差多远"两个问题。在当前实现里，AReaL也已经用`rejection_sampling`取代了早先的`behave_imp_weight_cap`/`behave_imp_weight_mode`，默认值改为关闭：`use_decoupled_loss=True`时如果不显式配置，行为过滤不会启用。

这篇把这些机制按"准入→损失→暂停握手→容量记账"串成一条链。此前我已经写过一篇[AReaL Code Walk Through](../code-walk-through_CN.md)，其中的`StalenessManager`一节介绍了容量公式的基本直觉；横向上，[16个开源RL框架的异步训练基础设施调研](../../async-rl-training-landscape/readme.md)比较过各框架的准入、版本与丢弃策略；另一篇[AReaL V2：微服务化与权重更新](../v2-service/readme.md)讲V2的服务边界与权重数据面。**这篇聚焦AReaL单框架的源码级推导与实现细节**，把`max_head_offpolicyness`、`rejection_sampling`、`prox_logp_method`、`m2_threshold`与暂停路径之间的耦合关系拆开讲清。

全文按四条主线推进：

1. 说明"旧数据"为什么不能靠版本号一刀切，以及AReaL在准入侧实际承担的职责；
2. 拆开`StalenessManager`的容量公式、等待与恢复状态以及`BatchTaskDispatcher`的三层门控，把staleness算成一笔可核对的账；
3. 进入损失侧，分析三策略分离、解耦损失、近端logp的四种计算方式、`rejection_sampling`与M2PO各自约束的统计量；
4. 把两层暂停握手、逐token版本戳与并发容量记账接起来，并指出源码中值得关注的边界与校验缺口。

## 旧数据为什么不能靠逐样本版本拒绝

### 一条轨迹里有多个版本

异步RL的常见直觉是"rollout在旧权重上生成，训练在新权重上消费"，但AReaL的实现比这句话更细：**版本号是逐token打的**。当请求被权重更新中止、暂停解除后客户端带已有前缀继续生成时，一条轨迹的前半段可能来自版本5、后半段来自版本6。v1的`RemoteInfEngine.agenerate`会在每次发起HTTP请求前先快照`request_version = self.get_version()`（[`remote_inf_engine.py:1002-1013`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1002-L1013)），响应返回后再把该快照追加到`accumulated_versions`（[`:1050-1052`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1050-L1052)）；v2的`InfBridge.agenerate`同样逐段累计`accumulated_versions`（[`inf_bridge.py:179`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L179)，[`:219-224`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L219-L224)），不过它在重试循环里读取版本的方式与v1有一处关键差异，后文在暂停握手一节展开。打包成训练张量时，prompt位置填`-1`，生成位置填各自的版本：

```python
# areal/experimental/openai/types.py:217-223（节选）
                versions = [-1] * resp.input_len + resp.output_versions
        else:
            logprobs = [0.0] * resp.input_len + resp.output_logprobs
            loss_mask = [0] * resp.input_len + [1] * resp.output_len
            versions = [-1] * resp.input_len + resp.output_versions
```

因此，一条轨迹的`versions`形如`[-1, -1, -1, 5, 5, 6, 6, 7, 7]`。如果按序列级版本拒绝，只要轨迹里有落后token，整条序列都要丢弃，连版本7新生成的token也会一并作废。**旧与新在token粒度上混在一起，序列级拒绝从粒度上就不匹配。**

### 标准PPO的clip为什么在异步下不够用

标准PPO假设行为策略与当前策略只差一步：`r_t = π_θ / π_old`在训练开始时接近1，clip（通常`eps_clip=0.2`）能把单步变化限制住。异步环境下，`π_old`可能是几步之前的策略，一条轨迹里还混着多个版本，此时`π_θ / π_behave`在训练一开始就可能远离1，clip把大量token直接裁掉，有效梯度趋近于零。源码里对非解耦模式下行为策略与近端策略合一的处理写得很直白：

```python
# areal/trainer/ppo/actor.py:300-314（节选）
        if not self.config.use_decoupled_loss and self.config.recompute_logprob:
            # Overwrite logprobs produced by the inference engine
            prox_logp_value = data["prox_logp"]
            if prox_logp_value is None:
                raise ValueError(
                    "prox_logp is None but recompute_logprob=True. "
                    "This indicates compute_logp() was skipped incorrectly."
                )
            old_logp = data["logprobs"] = prox_logp_value
        else:
            old_logp = torch.roll(data["logprobs"], shifts=-1, dims=-1)
            if not self.config.use_decoupled_loss:
                # prox logp not available, use inferenced logp
                data["prox_logp"] = old_logp
```

当`use_decoupled_loss=False`时，`prox_logp`与`old_logp`指向同一份数据（或把rollout logp覆盖成重算值），PPO ratio就退化成`π_θ/π_behave`；而`use_decoupled_loss=True`时，`old_logp`保留rollout时的logp，`prox_logp`由额外前向或版本插值给出，从而可以把`π_θ/π_behave`拆成两段。**这个拆分是后文所有损失修正的前提。**

### 源码里的拒绝入口

先沿着执行路径核对"拒绝"到底发生在哪里。训练侧向rollout要batch的入口是`prepare_batch`（主循环[`rl_trainer.py:783-792`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L783-L792)），允许传入`should_accept_fn`在轨迹完成后做布尔判定。`WorkflowExecutor._create_workflow_task`里的逻辑如下：

```python
# areal/infra/workflow_executor.py:1247-1284（节选，压缩了中间的dump分支）
                if traj is None:
                    should_accept_traj = False
                    reason = "returned_none"
                else:
                    if should_accept_fn is None:
                        should_accept = True
                    else:
                        should_accept = bool(should_accept_fn(traj))
                    should_accept_traj = bool(should_accept)
                    if not should_accept_traj and should_accept_fn is not None:
                        reason = "rejected"
                ...
                if should_accept_traj:
                    manager.on_rollout_accepted()
                    ...
                    return _RolloutResult(task_id=task_id, trajectory=traj)
                manager.on_rollout_rejected()
                ...
                return None
```

这里真正触发拒绝的只有三类情况：`traj is None`（workflow主动返回空）、`should_accept_fn(traj)`返回`False`（基于内容过滤，例如格式或长度）以及异常分支（[`:1299-1313`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L1299-L1313)）。**没有任何分支读取`traj["versions"]`来按版本号拒绝。**`versions`在`workflow_executor.py`里只出现在dump轨迹的辅助函数（[`:864-872`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L864-L872)、[`:974-1011`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L974-L1011)）里，`StalenessManager`本身也不接收逐样本版本。

配置层确实有一句容易误读的help：`max_head_offpolicyness`写的是"Maximum off-policyness for the head. If the current version is more than this many versions behind, the request will not be accepted."（[`cli_args.py:2566-2572`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2566-L2572)）。但它的实际落地路径不是"收到样本后查版本再拒绝"，而是由`StalenessManager.get_capacity()`控制是否允许再提交新任务。**所谓"request will not be accepted"，在代码里表现为没有容量配额去提交它，而不是生成完毕后再按版本丢弃。**

### 不做逐样本版本拒绝的工程考量

不做逐样本版本拒绝，有三条理由可以直接由源码支撑。第一，**partial rollout的版本是token级的**，序列级版本拒绝会误杀同一条轨迹里的新token，这一点由`output_versions`的逐token存储和`compute_prox_logp_approximations`里`versions >= 0`的逐token掩码（[`actor.py:1088-1104`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1088-L1104)）直接体现。第二，**准入侧已经通过容量预算约束整体版本差**，真正的高方差token可以在损失侧按更细粒度处理，无需在入口重复加一层版本过滤。第三，**入口处已经有与版本无关的内容过滤**（`should_accept_fn`），把"拒绝"拆成"内容过滤"与"损失侧mask"两件事，职责边界清晰，也便于独立测试。

另外两点属于工程权衡而非源码里的定量实测：一是被拒绝的轨迹会走`on_rollout_rejected`回收容量槽位（[`staleness_manager.py:159-166`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L159-L166)）且不进入训练，硬拒绝会造成已消耗推理算力的浪费；二是`active_submit_and_wait`在`dynamic_bs=False`时会持续提交直到收满`batch_size`个接受样本（[`workflow_executor.py:704-759`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L704-L759)），高比例硬拒绝会拉长凑满batch的提交轮次。

下面把"谁在拦截、依据什么、落在哪个粒度"汇总成一张表，它也澄清了为什么`rejection_sampling`并不是准入层的"版本拒绝"：

| 机制 | 粒度 | 判定依据 | 行为 | 源码 |
| --- | --- | --- | --- | --- |
| `should_accept_fn` / workflow返回`None` | 整条轨迹 | 内容（格式、长度等自定义条件）或workflow主动放弃 | 丢弃轨迹、回收容量 | [`workflow_executor.py:1247-1297`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L1247-L1297) |
| `StalenessManager.get_capacity()` | 全局预算 | 当前版本、已接受/运行中数量、并发上限 | 不给新任务提交配额 | [`staleness_manager.py:79-113`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L79-L113) |
| `rejection_sampling`（mask） | token或序列 | `π_prox/π_behave`或KL阈值 | 把`loss_mask`置0，token不参与梯度 | [`functional.py:185-437`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L185-L437) |
| `rejection_sampling`（clamp） | token或序列 | 同上 | 把行为重要性权重截断到`[lower, upper]` | 同上 |
| `m2_threshold`（M2PO） | 当前microbatch内排序 | `(log π_behave - log π_prox)^2` | 屏蔽二阶矩最高的一批token | [`actor.py:1220-1301`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1220-L1301) |

## 准入：把staleness变成容量预算

既然入口不查单条样本的版本号，AReaL就必须用另一套可计算的约束防止rollout跑得太超前。这一步的核心在`StalenessManager`。

### 容量公式的构造与算例

`StalenessManager`的构造参数只有四个：`version_provider`、`max_concurrent_rollouts`、`consumer_batch_size`、`max_staleness`（[`staleness_manager.py:40-63`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L40-L63)）。核心方法`get_capacity()`的完整实现如下：

```python
# areal/infra/staleness_manager.py:79-113
    def get_capacity(self) -> int:
        with self.lock:
            current_version = self.version_provider.get_version()
            # Calculate concurrency-based capacity
            max_concurrent_rollouts = max(1, self.max_concurrent_rollouts)
            concurrency_capacity = max_concurrent_rollouts - self.rollout_stat.running

            # Calculate staleness-based capacity
            ofp = self.max_staleness
            sample_cnt = self.rollout_stat.accepted + self.rollout_stat.running
            consumer_bs = max(1, self.consumer_batch_size)
            staleness_capacity = (ofp + current_version + 1) * consumer_bs - sample_cnt

            # Return the minimum of both constraints
            capacity = min(concurrency_capacity, staleness_capacity)
            return capacity
```

写成符号形式：设当前版本为$V$，允许的最大off-policy步数为$S$（`max_head_offpolicyness`），每步消费$B$条（`max(1, consumer_batch_size)`），并发上限为$C$（`max(1, max_concurrent_rollouts)`），已接受样本数为$n_a$、运行中样本数为$n_r$，则可用提交容量为

$$\text{capacity}=\min\left(C-n_r,\ (S+V+1)B-(n_a+n_r)\right).$$

第一项是并发约束，第二项是staleness预算。预算的推导很直接：到版本$V$为止，训练已经或即将消费的batch是0到$V$共$V+1$个，每个$B$条；系统最多允许rollout超前到版本$V+S$，因此生命周期内允许进入系统的总样本上限是$(V+S+1)B$。`n_a+n_r`是当前已接受和在途的样本总数，两者相减就是还能再提交的数量。**这套公式不读取任何样本的版本号**，它依赖的是"只要总样本数不超过上限，按每步消费$B$条、版本每步加1的节奏，缓冲区里的样本就不会超过$S$步落后"这一流控不变量；若消费速率偏离$B$，它提供的是一个近似上界。

再补一个上限函数和四个状态转移，账本就完整了。`get_pending_limit()`返回固定的$(S+1)B$（[`staleness_manager.py:69-77`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L69-L77)），用来限制待处理deque深度。四个回调对应四个计数器的转移：进入待处理队列时`on_rollout_enqueued`（`enqueued+1`）；真正提交给异步执行器时`on_rollout_submitted`（`enqueued-1`、`running+1`）；完成且接受时`on_rollout_accepted`（`running-1`、`accepted+1`）；完成但被拒绝时`on_rollout_rejected`（`running-1`、`rejected+1`）（[`staleness_manager.py:133-182`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L133-L182)）。**被拒绝的样本不进入`accepted`，因此不会占用staleness预算**，腾出的槽位立刻可被后续提交复用。

拿一组小数字验算一遍。取$S=2,B=8,C=32$，初始$n_a=n_r=0$：版本0时预算为$(2+0+1)\times 8=24$，并发容量32，有效容量为24；版本1时预算32、并发32，有效容量为32；版本2时预算40、并发32，受并发上限截断仍为32。若训练按每步8条正常消费，稳态下$n_a\approx V\times 8$，则`staleness_capacity`等于$(S+1)B-n_r=24-n_r$（例如当$n_r=16$时，剩余可提交容量为$8$），与训练绝对进度$V$无关。在`S=0`、`B=1`、`C=1`的默认配置下（默认值见[`cli_args.py:2562-2572`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2562-L2572)），版本0时预算为$(0+0+1)\times 1=1$；接受1条后`n_a=1`，容量归零，直到版本推进到1、预算变成2才释放下一条配额，这就是`max_head_offpolicyness=0`退化为同步RL的数学形态。

### Checkpoint恢复时的版本对齐

`StalenessManager`初始化时`accepted`从0开始，但从checkpoint恢复会让版本$V$直接跳到一个较大数值。如果不修正`accepted`，容量公式会给出$(S+V_{\text{recovered}}+1)B$，瞬间放出大量提交。`on_version_recovered`专门解决这一跳变：它将`accepted`对齐为`version * max(1, consumer_batch_size)`（[`staleness_manager.py:115-131`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L115-L131)），使恢复后的稳定容量保持在$(S+1)B-n_r$。该钩子由`rl_trainer.py`在trainer初始化阶段检测`if self.recover_info is not None`时调用，传入`recovery_version = self.recover_info.last_step_info.global_step + 1`，单控制器与SPMD两条路径分别取对应控制器的`staleness_manager`（[`rl_trainer.py:526-535`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L526-L535)）。

### 从容量到提交：三层门控

容量配额不会直接变成执行任务，而是要经过三层门控。第一层是`BatchTaskDispatcher._get_next_task_for_submission()`，只有"未暂停、容量大于0、待处理deque非空"三条同时成立才会弹出任务：

```python
# areal/infra/workflow_executor.py:464-477
    def _get_next_task_for_submission(self) -> TInput | None:
        with self._input_cv:
            while not self._shutdown_event.is_set():
                self._check_thread_exception()
                # There is capacity and pending inputs
                if (
                    not self.runner.paused.is_set()
                    and self.staleness_manager.get_capacity() > 0
                    and self._pending_inputs
                ):
                    return self._pending_inputs.popleft()
                self._input_cv.wait()

        return None
```

第二层是生产者线程`_commit_loop`：它把取出的任务交给`task_factory`，再调用`runner.submit`；若异步执行器的输入队列已满，它会捕获`TaskQueueFullError`，把任务塞回deque头部并等待`_has_runner_capacity`（[`workflow_executor.py:387-421`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L387-L421)）。第三层是主线程的`active_submit_and_wait`：它一边向deque补充输入，一边收割结果，每次允许入队的上限取两个预算的较小值：

```python
# areal/infra/workflow_executor.py:706-716
            with self._input_cv:
                pending_inputs = len(self._pending_inputs)
            cap_staleness = self.staleness_manager.get_pending_limit() - pending_inputs
            if self.runner.max_queue_size < batch_size:
                raise ValueError(
                    f"Inference engine config's queue size is too small: {self.runner.max_queue_size} < batch size {batch_size}."
                )
            cap_queue = self.runner.max_queue_size - (
                self.runner.get_input_queue_size() + batch_size
            )
            capacity = min(cap_staleness, cap_queue)
```

`cap_staleness`用固定的$(S+1)B$限制待处理deque深度，`cap_queue`则为执行器输入队列预留至少一个batch的空间。`queue_size`在v1控制器与`WorkflowExecutor`里均默认为`max_concurrent_rollouts * 16`（[`rollout_controller.py:257`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/rollout_controller.py#L257)、[`workflow_executor.py:1091`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L1091)），而`max_concurrent_rollouts`缺省回退为`consumer_batch_size`（[`rollout_controller.py:245-247`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/rollout_controller.py#L245-L247)）。三层的分工非常明确：**容量决定此刻能否提交，队列长度决定提交后能否立刻进入执行器，pending上限则防止容量未用完时待处理队列无限堆积。**

<div align="center">
  <img src="./pics/staleness-budget-and-gates.svg" alt="AReaL准入控制：Staleness容量公式、四计数器状态账本与三层提交门控" width="100%">
</div>

## 损失侧：三策略分离与三种折扣

准入层把样本的新旧程度框在了一个总量预算里，但进入训练batch的轨迹仍然包含跨版本的token。怎么在这些旧数据上稳定算梯度，就落到了损失侧。

### 三策略与IS因式分解

开启`use_decoupled_loss`后，AReaL把标准PPO里的`π_old`拆成三个策略对象：

| 策略 | 符号 | 数据来源 | 代码变量 |
| --- | --- | --- | --- |
| 行为策略 | $\pi_{\text{behave}}$ | rollout生成时缓存的logprob，逐token带版本 | `old_logp` / `input_data["logprobs"]` |
| 近端策略 | $\pi_{\text{prox}}$ | 额外前向重算，或版本插值近似 | `prox_logp` / `proximal_logprobs` |
| 当前策略 | $\pi_\theta$ | 训练前向（带梯度） | `logprobs` |

它利用的恒等式是

$$\frac{\pi_\theta}{\pi_{\text{behave}}}=\underbrace{\frac{\pi_\theta}{\pi_{\text{prox}}}}_{\text{内层PPO ratio}}\times\underbrace{\frac{\pi_{\text{prox}}}{\pi_{\text{behave}}}}_{\text{外层行为修正}}.$$

内层的`π_θ/π_prox`只差一步（近端到当前），PPO clip可以正常工作；外层的`π_prox/π_behave`衡量行为策略到近端策略的偏移，不参与PPO clip，而是通过拒绝采样或截断单独控方差。`ppo_actor_loss_fn`把这两层写在同一段计算里：先算`ratio = exp(logprobs - proximal_logprobs)`并执行PPO clip与可选的dual-clip，再乘上外层行为权重：

```python
# areal/utils/functional/functional.py:545-571（节选）
    clipped_ratio = torch.clamp(
        ratio,
        1.0 - eps_clip,
        1.0 + (eps_clip if eps_clip_higher is None else eps_clip_higher),
    )

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * clipped_ratio
    clip_mask = pg_loss1.detach() < pg_loss2.detach()
    pg_loss = torch.max(pg_loss1, pg_loss2)
    if c_clip is not None:
        assert c_clip > 1.0, c_clip
        pg_loss3 = torch.sign(advantages) * c_clip * advantages
        dual_clip_mask = pg_loss3.detach() < pg_loss.detach()
        pg_loss = torch.min(pg_loss, pg_loss3)
    ...
    if rejection_sampling is not None:
        behave_approx_kl = proximal_logprobs.detach() - old_logprobs.detach()
        behave_mask = (behave_imp_weight > 0).logical_and(loss_mask.bool())
        behave_approx_kl = torch.where(behave_mask, behave_approx_kl, 0.0)
        pg_loss = pg_loss * behave_imp_weight

    logging_loss = pg_loss.detach()
    pg_loss = torch.where(loss_mask, pg_loss, 0).sum() / loss_mask_count
```

这里有三处容易忽略的实现细节。第一，`behave_imp_weight`只通过乘法作用在`pg_loss`上，`proximal_logprobs`与`old_logprobs`均已`detach()`，梯度只沿`logprobs`流向当前策略，因此它纯粹是外层乘法修正。第二，`loss_mask_count`在进入函数时就按原始有效token数锁定（[`functional.py:502-506`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L502-L506)）；当`rejection_sampling`的mask模式过滤掉部分token后，分母并不随之缩小，等价于在失活token比例升高时自动缩小有效步长，避免放大剩余token的梯度。第三，`stat_loss_mask`保留的是过滤前的mask（[`:507-512`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L507-L512)），token模式下的`ratio`（[`:538`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L538)）、`clip_mask`与`dual_clip_mask`（[`:572-573`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L572-L573)）均按原mask统计，不过`sequence`模式调用`_compute_sequence_level_ratio_and_advantages`时传入的是过滤后的`loss_mask`（[`:533-535`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L533-L535)），聚合统计口径与token模式略有差别。

### 外层过滤：`rejection_sampling`的配置与统计性质

`PPOActorConfig`已经移除早先的`behave_imp_weight_cap`和`behave_imp_weight_mode`，由`RejectionSamplingConfig`取代（docstring明确注明"Replaces the removed `behave_imp_weight_cap` and `behave_imp_weight_mode`"，[`cli_args.py:1541-1553`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1541-L1553)），而`rejection_sampling`字段默认值为`None`（[`cli_args.py:1853-1860`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1853-L1860)）。如果打开`use_decoupled_loss=True`却未配置`rejection_sampling`，`__post_init__`会打印一条warning，提示要恢复早先`cap=5.0`、`token_mask`的等价行为需显式配置`level: token, action: mask, metric: ratio, upper: 5.0`（[`cli_args.py:1974-1989`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1974-L1989)）。

`RejectionSamplingConfig`自身的默认字段为`level="token"`、`action="mask"`、`metric="ratio"`、`agg="mean"`、`upper=5.0`、`lower=None`（[`cli_args.py:1570-1637`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1570-L1637)）。它支持token/序列两种粒度、mask/clamp两种动作、ratio与KL类指标；序列级聚合时，ratio在log空间求几何平均，KL类指标按算术求和、均值或最大值汇总。`__post_init__`同时施加了几条约束：ratio模式的`upper`必须大于1.0，clamp模式只支持ratio且将`lower`默认设为0.0（[`cli_args.py:1670-1697`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1670-L1697)）。

过滤的核心逻辑在`apply_rejection_sampling`：先算`log_ratio = log(π_prox/π_behave)`，再按`metric`得到判定量（ratio即`exp(log_ratio)`，KL调用`KLEstimator`），并算行为权重`w=exp(log_ratio)`。mask模式将越界token或序列从`loss_mask`剔除，clamp模式保留mask而只把`w`截断到`[lower, upper]`：

```python
# areal/utils/functional/functional.py:402-437（节选，token级；序列级同构）
    else:
        # Token level
        if config.action == "mask":
            in_bounds = _check_bounds(metric, config)
        else:
            # clamp mode: directly clamp importance weight
            behave_imp_weight = behave_imp_weight.clamp(
                min=config.lower if config.lower is not None else 0.0,
                max=config.upper,
            )

    # Step 5: Update loss_mask or keep it based on action mode
    if config.action == "mask":
        candidates = loss_mask.bool()
        updated_mask = (candidates & in_bounds).to(loss_mask.dtype)
        filtered_count = (candidates & ~in_bounds).sum().item()
        total_count = candidates.sum().item()
        filtered_fraction = filtered_count / max(total_count, 1)
    else:
        # clamp mode: loss_mask unchanged
        updated_mask = loss_mask
        ...
    behave_imp_weight = torch.where(updated_mask.bool(), behave_imp_weight, 0.0)
```

两种动作的偏差-方差权衡不同。**clamp是截断，保留token但把权重压在$[L,C]$内**：当$w>C$时梯度乘子降为$C$，样本仍贡献梯度，偏差小于直接丢弃，但不再是严格无偏的IS估计。**mask是拒绝，把越界token的梯度置0**：梯度方差更低（被屏蔽token不贡献方差），但丢弃了这些token的梯度贡献，偏差更大。源码没有提供"无上界原始w"的开关：只要`rejection_sampling`为`None`，就不会乘行为权重（等价于`w=1`）。

若把乘子$w$截断或过滤在$C$以内，加权项的乘子二阶矩上界会从无界的$\mathbb{E}[w^2]$降到至多$C^2$（clamp）或至多$C^2\cdot P(w\le C)$（mask），例如$C=5.0$对应乘子二阶矩上界$25$。**这约束的是乘子二阶矩，而不是完整梯度方差的严格上界**；实际梯度方差还取决于$w$与梯度$g$的相关性、动作分布以及PPO clip的触发状态。

关于`rejection_sampling`还有两个容易忽略的实现细节。其一，`M2PO`在调用`ppo_actor_loss_fn`之前就已经收窄了`loss_mask`（[`actor.py:817-819`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L817-L819)），因此M2PO屏蔽的token不会计入`ppo_actor_loss_fn`的`loss_mask_count`，而`rejection_sampling`屏蔽的token仍计入分母；同时开启两者时，有效学习率的变化不能混为一谈。其二，`cli_args.py`在`use_decoupled_loss=False`且配置了`rejection_sampling`时只打一条warning（"Filtering will be ignored."，[`cli_args.py:1970-1973`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1970-L1973)），但`actor.py:557`和`:870`仍会**无条件把`rejection_sampling`传进`ppo_actor_loss_fn`**（[`actor.py:557`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L557)、[`:870`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L870)）。运行时之所以通常"不生效"，不是因为跳过了过滤分支，而是依赖非解耦下`prox_logp == old_logp`（`log_ratio = 0`）使`ratio`/`kl_k2`/`kl_k3`恒落入合法区间；如果用户配了一个把`0`排除在外的区间（例如`kl_k1`配`upper < 0`或`lower > 0`），过滤分支依然会被触发。

### M2PO：用当前microbatch的二阶矩做二次保险

`m2_threshold`默认为`None`（[`cli_args.py:1736-1738`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1736-L1738)）。非空时，`_apply_m2po_masking`在进入损失函数前对当前microbatch内的有效token计算

$$M_{2,i}=(\log\pi_{\text{behave}}(a_i|s_i)-\log\pi_{\text{prox}}(a_i|s_i))^2,$$

再按$M_2$降序排序，找到最小的$k$使剩余后缀的均值低于阈值，并将前$k$个token从`loss_mask`中屏蔽：

```python
# areal/trainer/ppo/actor.py:1276-1300（节选）
    # Suffix sums: S[i] = sum(sorted_m2[i:])
    suffix_sums = sorted_m2.flip(0).cumsum(0).flip(0)

    # Number of elements in suffix: N[i] = n - i
    counts = torch.arange(n, 0, -1, device=sorted_m2.device, dtype=sorted_m2.dtype)

    # Average of suffix: A[i] = S[i] / N[i]
    avg_m2_suffix = suffix_sums / counts

    # Find the first index `k` where the average of the rest is below threshold.
    below_threshold_indices = torch.where(avg_m2_suffix < m2_threshold)[0]

    if len(below_threshold_indices) > 0:
        num_to_mask = below_threshold_indices[0].item()
    else:
        # All suffix averages are >= threshold. Mask all but one to satisfy assertion.
        num_to_mask = n - 1

    loss_mask = torch.ones_like(sorted_m2, dtype=torch.bool)
    if num_to_mask > 0:
        loss_mask[:num_to_mask] = False

    if loss_mask.sum() == 0:
        raise RuntimeError("All tokens are masked out when getting the m2po loss mask.")
```

拿一组手算数字走一遍：设有效token的$M_2$降序为`[0.9, 0.4, 0.1, 0.05]`，阈值`0.2`，后缀均值依次为`0.3625, 0.1833, 0.075, 0.05`，首个低于阈值的索引是1，于是屏蔽最高的1个token，保留`[0.4, 0.1, 0.05]`（均值0.1833）。如果所有后缀均值都大于等于阈值，代码会屏蔽到只剩1个token，避免整批mask变空触发异常。**M2PO控制的是当前microbatch内有效token的平均二阶矩，而`rejection_sampling`控制的是单个token或序列的比率/KL是否越界**，两者一个控批内均值、一个控局部极值。AReaL仓库算法文档`docs/en/algorithms/m2po.md`报告M2PO在256步staleness下仍可维持训练稳定。

### 近端logp：重算、插值与复用

`use_decoupled_loss=True`时，`prox_logp`的来源由`prox_logp_method`决定（[`cli_args.py:1869-1880`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1869-L1880)）：

| 方法 | `prox_logp`来源 | 额外前向 | 默认 | 备注 |
| --- | --- | --- | --- | --- |
| `recompute` | 训练前额外一次`compute_logp` | 是 | ✅ | 精确；`should_compute_prox_logp`返回True |
| `metrics` | 同`recompute`，额外记录近似误差 | 是 | | 用重算值训练，另算近似指标 |
| `loglinear` | 行为logp与当前logp的对数空间插值 | 否 | | 用逐token版本算$\alpha$ |
| `reuse_train_logp` | 复用训练前向的`logprobs` | 否 | | 要求`ppo_n_minibatches=1` |
| 非解耦 + `recompute_logprob=True` | 重算值覆盖`old_logp` | 是 | | 非解耦损失，但会额外前向 |

`should_compute_prox_logp`的判定条件是`use_decoupled_loss and not method.skips_forward_pass()`，或非解耦且`recompute_logprob=True`（[`cli_args.py:1898-1909`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1898-L1909)），其中只有`loglinear`和`reuse_train_logp`跳过额外前向（[`constants.py:36-55`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/constants.py#L36-L55)）。训练主循环在`ppo_update`之前按该判定决定是否调用`actor.compute_logp`并将结果写入每条轨迹的`prox_logp`（[`rl_trainer.py:900-917`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L900-L917)）。尽管仓库算法文档`docs/en/algorithms/prox_approx.md`报告在Qwen2.5-1.5B、GSM8K、300步、8步staleness配置下`loglinear`能将训练耗时从207分钟降到163分钟（任务reward从0.954到0.937，评估reward从0.795到0.799），源码里的默认选项依然保持为精确重算`recompute`。

`loglinear`的插值逻辑位于`compute_prox_logp_approximations`：

```python
# areal/trainer/ppo/actor.py:1080-1118（节选）
    # Assume proximal version is current_version - 1 (last broadcast)
    v_proximal = current_version - 1
    v_behave = versions.float()
    v_theta = float(current_version)
    generated_tokens_mask = versions >= 0
    version_diff = v_theta - v_behave
    version_gap = v_proximal - v_behave
    alpha = torch.where(
        (version_diff > 0) & generated_tokens_mask,
        version_gap / version_diff,
        torch.zeros_like(v_behave),
    )
    alpha = torch.clamp(alpha, 0.0, 1.0)
    ...
        if m == PROX_APPROX_METHOD_LOGLINEAR:
            # log(p_prox) = (1-α)·log(p_behave) + α·log(p_theta)
            approximations[PROX_APPROX_METHOD_LOGLINEAR] = old_logp + alpha * (
                logprobs - old_logp
            )
```

这里$\alpha=(v_{\text{prox}}-v_{\text{behave}})/(v_\theta-v_{\text{behave}})$，prompt token（版本`-1`）被`versions >= 0`显式排除，$\alpha$被夹在$[0,1]$。代入具体数字：$v_\theta=8$、$v_{\text{prox}}=7$，生成token的$v_{\text{behave}}=5$时$\alpha=(7-5)/(8-5)=2/3$，$v_{\text{behave}}=6$时$\alpha=1/2$，$v_{\text{behave}}=7$时$\alpha=0$（直接取行为logp）；若`old_logp=-2.3`、当前`logprobs=-1.8`，则$v_{\text{behave}}=5$处的插值结果为$-2.3+\frac{2}{3}\times 0.5\approx -1.967$。该近似假设log-prob随版本号线性演变，源码在版本差较大时没有强制告警门槛；需要评估近似误差时，可以开启`metrics`模式同时计算`loglinear`、`linear`、`rollout`三种近似并与真实重算值对比（[`actor.py:1055-1135`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1055-L1135)）。

<div align="center">
  <img src="./pics/decoupled-loss-three-policy.svg" alt="AReaL解耦损失：三策略IS因式分解、M2PO与rejection_sampling的分母口径差异" width="100%">
</div>

### 三层控制的职责边界

把准入、损失和近端近似放在同一张表里，它们各自负责一段：

| 层 | 控制变量 | 粒度 | 生效时机 | 默认 | 源码 |
| --- | --- | --- | --- | --- | --- |
| 准入预算 | `max_head_offpolicyness`、`max_concurrent_rollouts`、`consumer_batch_size` | 全局样本数/并发数 | 提交rollout前，`get_capacity()` | `0`、`None`、`1` | [`staleness_manager.py:79-113`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L79-L113) |
| 行为修正 | `rejection_sampling`（`mask`/`clamp`，ratio/KL，token/sequence） | token或序列 | `ppo_actor_loss_fn`内 | `None`（关闭） | [`functional.py:452-596`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L452-L596) |
| 二阶矩过滤 | `m2_threshold` | 当前microbatch内排序 | `ppo_actor_loss_fn`之前 | `None` | [`actor.py:1220-1301`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1220-L1301) |
| 近端近似 | `prox_logp_method` | token | 训练前准备/logp解析 | `recompute` | [`actor.py:1055-1217`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1055-L1217) |
| 解耦损失 | `use_decoupled_loss` | 整个PPO目标 | 损失构造 | `False` | [`cli_args.py:1847-1852`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1847-L1852) |

合起来看，**准入预算负责把样本总体滞后框住，解耦损失负责在旧数据上定义可clip的内层PPO ratio，行为修正与M2PO负责把跨版本偏移带来的高方差乘子压住**。当`use_decoupled_loss=False`时，行为权重因`prox=behave`退化为1，M2PO也失去行为与近端之间的差异，实际起约束作用的只剩准入预算与标准PPO clip。

## 软暂停：让权重更新与在途生成握手

损失侧已经能消费混合版本轨迹，但系统侧还有一个绕不开的问题：训练算完新权重、准备向推理引擎写回时，推理卡上还有长序列在途生成，如何安全切出空档写入权重、又不把半截生成全盘丢弃？AReaL通过两层暂停与客户端续生成来解决。

### 两层暂停的分工

源码里有两套名称相近、层次完全不同的暂停接口：

**第一层是调度器暂停（`rollout.pause()`）**，它阻止`BatchTaskDispatcher`继续从deque取新任务，调用链为`rollout.pause()`→`WorkflowExecutor.pause()`→`BatchTaskDispatcher.pause()`→`AsyncTaskRunner.pause()`。`AsyncTaskRunner.pause`只执行`self.paused.set()`，已在运行的asyncio任务不被打断（[`async_task_runner.py:628-635`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/async_task_runner.py#L628-L635)），主循环见`paused`置位后`await asyncio.sleep(poll_sleep_time)`并`continue`（[`async_task_runner.py:326-329`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/async_task_runner.py#L326-L329)）。v1的`RolloutController.pause()`除暂停本地dispatcher外，还会通过`_collective_rpc("pause")`通知远端worker（[`rollout_controller.py:1300-1304`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/rollout_controller.py#L1300-L1304)）；v2的`RolloutControllerV2.pause()`只暂停本地`WorkflowExecutor`（[`inference_service/controller/controller.py:1520-1531`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1520-L1531)），因为v2的workflow运行在控制器进程内，任务通过HTTP发往`data_proxy`。

**第二层是服务端暂停（`rollout.pause_generation()`）**，它让推理server中止在途生成并腾出安全窗口。v2的`RolloutControllerV2.pause_generation()`并发向所有`data_proxy`发`/pause_generation`（[`controller.py:1579-1600`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1579-L1600)）；注意这里`_async_pause_generation`只有在**全部**worker都失败（`len(failed) == len(results)`）时才会抛`RuntimeError`，部分worker失败只打错误日志并继续执行。`data_proxy`收到请求后调`InfBridge.pause()`，先将`PauseState`置`True`，再向推理后端发pause请求（[`data_proxy/app.py:483-492`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/app.py#L483-L492)、[`inf_bridge.py:94-106`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L94-L106)）。v1则由训练引擎在权重同步内部调用`rollout_engine.pause_generation()`（FSDP路径见[`fsdp_engine.py:1608-1612`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L1608-L1612)和[`:1687-1692`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L1687-L1692)），再由`RemoteInfEngine.pause_generation`遍历后端发请求（[`remote_inf_engine.py:1447-1465`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1447-L1465)）。

在训练主循环里，`self.rollout.pause()`位于`ppo_update`完成之后、权重更新之前（[`rl_trainer.py:1001-1002`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1001-L1002)），而`pause_generation`与`continue_generation`则包裹在真正执行权重写入的那一层里。**在v2中，这层是`GatewayTrainController.update_weights`**：

```python
# areal/v2/training_service/controller/controller.py:1147-1163
    def update_weights(self, meta: Any) -> None:
        if self._weight_update_ctrl is None or self.rollout is None:
            raise RuntimeError(
                "connect_engine() must be called before update_weights()"
            )
        self.rollout.pause_generation()
        assert meta.version is not None and meta.version > 0, (
            f"meta.version must be a positive integer, got {meta.version}"
        )
        result = self._weight_update_ctrl.update_weights(version=meta.version)
        self.rollout.continue_generation()
        logger.info(
            "Weight update v%d completed (%s, %.0fms)",
            meta.version,
            result.status,
            result.duration_ms,
        )
```

在v1中，这层落在训练引擎内部：FSDP的`_update_weights_from_distributed`在rank 0上先调`pause_generation()`，完成桶广播后再调`continue_generation()`，disk路径同理（[`fsdp_engine.py:1695-1724`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/fsdp_engine.py#L1695-L1724)）。两代架构虽然把服务端暂停放在了不同组件，顺序原则完全一致：**服务端暂停必须在第一份新权重写入前完成，服务端恢复必须在最后一份写入后触发**。`pause_generation()`本身是同步HTTP链，返回即表示server已响应；v1在发完pause请求后还会按`pause_grace_period`（默认`0.0`，[`cli_args.py:2631-2636`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2631-L2636)）执行`time.sleep`（[`remote_inf_engine.py:1463-1465`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1463-L1465)），而v2的`InfBridge.pause`不设额外sleep，直接依赖HTTP响应语义。

### SGLang与vLLM的服务端暂停路径

两种推理后端在服务端暂停时都会主动中止在途请求，而非被动等待自然结束。先看SGLang：v1的`SGLangBackend`会顺序发送两段`/pause_generation`请求：

```python
# areal/engine/sglang_remote.py:351-376
    def get_pause_request(self, mode: str | None = None) -> HttpRequest:
        """Get SGLang pause request."""
        payload = {} if mode is None else {"mode": mode}
        return HttpRequest(endpoint="/pause_generation", payload=payload)

    def get_pause_requests(self) -> list[HttpRequest]:
        """Pause in two steps so memory can be released safely.

        The first request keeps SGLang's default mode, which aborts in-flight
        requests and returns their partial output so the client resumes them by
        extending the prompt. That also leaves the scheduler fully idle, which
        SGLang requires before releasing memory.

        The second request looks redundant because Scheduler.pause_generation
        sets its paused flag unconditionally, but the abort path never reaches
        the scheduler: TokenizerManager forwards the request only for non-abort
        modes, and otherwise just drains via abort_request(). Abort therefore
        raises the tokenizer's own gate while the scheduler keeps scheduling.
        Only an in-place pause raises the scheduler flag that the colocate loop
        watches before it services awex work, and by then the abort has already
        left nothing for that mode to retain.
        """
        return [
            self.get_pause_request(),
            self.get_pause_request(mode="in_place"),
        ]
```

这段注释把SGLang内部两段机制讲得很透：第一段空payload走SGLang默认模式，中止在途请求并返回已生成的部分输出，让客户端靠扩展prompt续生成；第二段发`mode="in_place"`，用于在colocate模式下把scheduler自身的paused标志拉起，供awex循环安全接管（顺带一提，`remote_inf_engine.py:1452`的注释误把第二段写成了`retract`，实际发出的payload是`sglang_remote.py:375`里的`mode="in_place"`）。v2的`SGLangBridge`只发第一段空payload的`/pause_generation`（[`sglang/bridge.py:146-150`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/sglang/bridge.py#L146-L150)），`InfBridge.pause`也仅调用一次`get_pause_request()`（[`inf_bridge.py:94-99`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L94-L99)）。

再看vLLM。`areal_vllm_server.py`直接委托vLLM的`pause_generation`中止请求并清缓存：

```python
# areal/engine/vllm_ext/areal_vllm_server.py:309-330
@router.post("/areal_pause_generation")
async def areal_pause_generation(raw_request: Request):
    logger.info("API server starts areal_pause_generation and aborts all requests")
    llm = raw_request.app.state.engine_client
    # Abort all running and waiting requests
    _generation_run_event.clear()
    await llm.pause_generation(
        wait_for_inflight_requests=False,
        clear_cache=True,
    )
    await llm.reset_mm_cache()

    return to_json_response(True, "Generation paused and all requests aborted")


@router.post("/areal_continue_generation")
async def areal_continue_generation(raw_request: Request):
    logger.info("API server starts areal_continue_generation")
    llm = raw_request.app.state.engine_client
    await llm.resume_generation()
    _generation_run_event.set()
    return to_json_response(True, "Generation continued")
```

`_generation_run_event.clear()`先于`await llm.pause_generation`执行，新到达的请求会在`/v1/completions`入口的`_wait_if_paused()`处挂起（[`:333-336`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/vllm_ext/areal_vllm_server.py#L333-L336)、[`:349-357`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/vllm_ext/areal_vllm_server.py#L349-L357)）；直到`pause_generation(wait_for_inflight_requests=False, clear_cache=True)`与`reset_mm_cache()`全部完成才返回HTTP 200，响应本身就是"在途请求已中止、缓存已清空"的同步屏障。

### 客户端如何接回被打断的请求（及v1与v2的打戳差异）

服务端暂停负责把请求中止，真正让partial rollout成立的是客户端的重试循环。v1的`RemoteInfEngine.agenerate`在每轮循环前先等待`workflow_executor.is_paused()`解除，再快照当前版本、发起请求并累计token、logprob与版本，只要`stop_reason`不是`stop`、`tool_calls`或`length`且未达最大长度就继续下一轮：

```python
# areal/infra/remote_inf_engine.py:990-1013（节选）
        stop_reason = None
        ori_max_new_tokens = gconfig.max_new_tokens
        while (
            stop_reason not in ["stop", "tool_calls", "length"]
            and len(accumulated_output_tokens) < ori_max_new_tokens
        ):
            # Request is interrupted, wait for some time to avoid interfering
            # with update weights requests
            while self.workflow_executor.is_paused():
                await asyncio.sleep(0.5)

            # Pin the version that serves this request. A trajectory may span
            # several weight versions, so each segment must be attributed to the
            # version that actually generated it rather than to whichever
            # version is current once the response arrives.
            request_version = self.get_version()

            # Build request using backend
            http_req = self.backend.build_generation_request(
                req,
                with_lora=self.config.use_lora,
                version=request_version,
            )
```

v2的`InfBridge.agenerate`采用同构的异步重试循环：每轮先检查`while await self.pause_state.is_paused(): await asyncio.sleep(self.resubmit_wait)`，再用`patch_generation_request`把已生成token拼回输入并缩减`remaining`预算，收到`stop_reason == "abort"`后继续重试（`max_resubmit_retries`默认20、`resubmit_wait`默认0.5，[`inf_bridge.py:162-265`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L162-L265)）。

**但v1和v2在"给本段token打哪个版本戳"这件事上并不等价。**v1严格遵守"按发起本段时的版本打戳"契约：它在发HTTP请求前先快照`request_version = self.get_version()`（[`remote_inf_engine.py:1005`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1005)），响应返回后追加`[request_version] * len(gen_result.output_tokens)`（[`:1050-1052`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1050-L1052)）。而v2只在循环外构造初始请求时传入了一次`version=self._version`（[`inf_bridge.py:179`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L179)），重试循环内调用`await self._send_request(http_req)`（[`:219`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L219)）之前**没有**对`self._version`做快照，而是在HTTP响应返回后直接追加`[self._version] * len(result.output_tokens)`（[`:224`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L224)）。如果某段请求在途期间（尤其是`continue_generation()`解除`pause_state`之后、而`set_version(new_version)`尚未落完之前）`set_version()`并发修改了`self._version`，v2就会把该段token打成**响应到达时**的新版本，而非实际生成时的旧版本。训练侧广播版本号的路径分别在v2的[`inference_service/controller/controller.py:1162-1191`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1162-L1191)、[`data_proxy/app.py:533-545`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/data_proxy/app.py#L533-L545)与v1的[`rollout_controller.py:1287-1294`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/controller/rollout_controller.py#L1287-L1294)。

有了逐token版本，partial rollout在算法侧才形成闭环：`compute_prox_logp_approximations`按每个token自己的`v_behave`算$\alpha$，`_log_version_staleness_stats`也据此统计平均与最大staleness（[`actor.py:1516-1560`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L1516-L1560)）。**混合版本轨迹不是异常，而是被逐token版本和逐token修正显式支持的常规形态。**

### 训练循环里的完整时序

把两层暂停放回训练主循环，各组件按T1到T9依次协作：

<div align="center">
  <img src="./pics/async-pause-handshake-timeline.svg" alt="AReaL训练主循环两层暂停握手时序、逐token版本轨迹与v1/v2契约差异" width="100%">
</div>

这个时序里有三个容易误读的关键点。第一，**`ppo_update`发生在两层暂停之前**：`rl_trainer.py:954`先执行`self.actor.ppo_update(adv_batch)`，随后才在`:1002`调用`self.rollout.pause()`停掉调度器提交，再在`:1018`进入`update_weights()`触发`pause_generation()`。因此在整个`ppo_update`期间，两层暂停均未开启，rollout持续与训练计算重叠；`rollout.pause()`到`pause_generation()`之间只是停止派发新任务，在途请求继续生成。第二，**`continue_generation()`发生在`update_weights`内部，而`rollout.resume()`发生在save、eval与stats之后**（[`rl_trainer.py:1002`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1002)、[`:1107-1116`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1107-L1116)）。于是在服务端恢复生成到dispatcher恢复提交之间，存在一段"server已可解码、但dispatcher不再发新任务"的窗口；此外在最后一步训练结束后主循环会显式跳过`rollout.resume()`，防止dispatcher把残留任务打向正在拆除的server（[`rl_trainer.py:1101-1106`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1101-L1106)）。第三，**`pause_generation`的调用归属随架构而异**：v2统一落在`GatewayTrainController.update_weights`，v1落在FSDP或Megatron引擎的权重更新内部；`_update_weights_and_publish_version`本身只负责调用`actor.update_weights`、`set_version`以及AWEX colocate模式下的额外恢复（[`rl_trainer.py:596-620`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L596-L620)）。

### 中止续生成与等待自然完成的权衡

为什么不让推理服务端等待所有在途请求自然完成后再更新权重？如果采用自然等待，只要batch里有一条32K的长CoT正在解码，整组训练卡就必须空等它跑完才能写新权重。AReaL采取的策略正好相反：vLLM在pause时直接设`wait_for_inflight_requests=False`并清cache，SGLang默认模式中止请求并返回部分输出，客户端重试循环再把已生成前缀接回继续解码，把长尾请求切分到多个权重版本上完成。

这一选择的代价同样具体：若某后端在abort时未完整返回已生成token，这部分计算就会损失，且每次中断续生成都会带来一次额外的HTTP往返与前缀prefill开销。代码通过`max_resubmit_retries`、`resubmit_wait`与`pause_grace_period`控制重试节奏，但无损续接与KV复用程度最终取决于推理后端自身的实现与prefix cache策略。关于其他框架在partial rollout与中断恢复上的设计路线，可以对照[部分rollout与软暂停](../../partial-rollout/readme.md)。

### 并发与容量记账

最后把容量与并发涉及的所有账本合在一张表里：`StalenessManager`管样本级账，`BatchTaskDispatcher`和`AsyncTaskRunner`管任务与队列级账，推理server内部管请求与缓存级账，它们通过`on_rollout_*`回调和`version_provider`串接：

| 账本 | 计数器/上限 | 增减入口 | 读取位置 | 源码 |
| --- | --- | --- | --- | --- |
| StalenessManager | `accepted`、`running`、`enqueued`、`rejected` | `on_rollout_enqueued/submitted/accepted/rejected` | `get_capacity()`读`accepted+running` | [`staleness_manager.py:79-166`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L79-L166) |
| StalenessManager | `get_pending_limit()=(S+1)B` | 无状态，纯函数 | `active_submit_and_wait`的`cap_staleness` | [`staleness_manager.py:69-77`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/staleness_manager.py#L69-L77) |
| BatchTaskDispatcher | `_pending_inputs` deque、`_active_task_ids`、`_pending_results` | `submit_task_input`、`_commit_loop`、`_fetch_loop` | 提交与结果收割 | [`workflow_executor.py:387-462`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L387-L462) |
| AsyncTaskRunner | `input_queue`/`output_queue`上限`max_queue_size`、`paused`事件 | `submit`、`pause`/`resume`、uvloop线程 | 入队/出队、暂停态 | [`async_task_runner.py:161-197`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/async_task_runner.py#L161-L197) |
| 推理server | running/waiting请求、KV/prefix cache | `pause_generation`、`abort`、`resume_generation` | 暂停与恢复 | [`areal_vllm_server.py:309-330`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/vllm_ext/areal_vllm_server.py#L309-L330) |
| 训练步 | 版本号`new_version=global_step+1` | `_update_weights_and_publish_version` | 更新与`set_version` | [`rl_trainer.py:1015-1018`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/rl_trainer.py#L1015-L1018) |

这里有两处看似遗漏、实则有意的设计。第一，`enqueued`虽然单独计数，却不进入`get_capacity()`，容量只统计`accepted+running`，deque深度则由`get_pending_limit()`单独封顶；因此已入队但未提交的任务不会让`capacity`变负。第二，`rejected`同样不占`get_capacity()`，被拒样本只令`running`减1，空出的槽位立即归还。另外，`AsyncTaskRunner`的队列有界，队列满时`submit`抛`TaskQueueFullError`，`_commit_loop`把任务退回deque头部等待（[`workflow_executor.py:404-414`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/workflow_executor.py#L404-L414)）。**所以系统的有效并发不是单一的队列长度，而是staleness预算、deque深度、runner队列上限与并发上限四者共同取小的结果**；单纯把`max_head_offpolicyness`调大时，若`max_concurrent_rollouts`或`queue_size`先触顶，多出的预算只会停在待处理队列里。

## 源码边界与值得留意的实现细节

走完准入、损失和暂停三条线，源码里还有几处接口不一致或运行时边界值得排查：

- **`binary_kl`的配置校验缺口**：`RejectionSamplingConfig.metric`的help选项、`apply_rejection_sampling`的计算分支（[`functional.py:248-258`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L248-L258)）以及示例配置`examples/math/gsm8k_kpop.yaml:79`都支持`binary_kl`（KPop），但`__post_init__`里的`_VALID_METRICS`只列了`("ratio", "kl_k1", "kl_k2", "kl_k3")`（[`cli_args.py:1643-1660`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L1643-L1660)），通过`RejectionSamplingConfig`直接实例化`metric="binary_kl"`会在启动校验时触发`ValueError`。
- **v2 `InfBridge.agenerate`的版本读取竞态**：如前文所示，v2循环内未在`await self._send_request(http_req)`前快照`self._version`，而是在响应返回后直接追加`[self._version]`（[`inf_bridge.py:219-224`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L219-L224)）；一旦在途请求横跨`set_version()`调用，所打版本号会偏新一步。
- **`max_head_offpolicyness`的help与实现语义错位**：help写超龄请求"will not be accepted"，实际实现是总样本容量流控，不存在逐样本版本检查。
- **M2PO与`rejection_sampling`的归一化分母不同**：M2PO在`ppo_actor_loss_fn`之前收窄mask并缩小分母，`rejection_sampling`在函数内部收窄mask而保持进入时的`loss_mask_count`不变（[`actor.py:817-819`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/trainer/ppo/actor.py#L817-L819)、[`functional.py:502-525`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/utils/functional/functional.py#L502-L525)）。
- **`AsyncTaskRunner`暂停期间已完成任务的收割时机**：`_run_async_loop`在`paused`置位后直接`sleep`、`continue`（[`async_task_runner.py:326-329`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/async_task_runner.py#L326-L329)），暂停期间恰好跑完的任务结果要等恢复后再由主循环集中收走。
- **暂停链的超时与部分失败语义**：v2的`InfBridge.pause()`和`resume()`均使用10.0秒超时（`offload()`为30.0秒，[`inf_bridge.py:94-112`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/inf_bridge.py#L94-L112)），且`RolloutControllerV2._async_pause_generation`只在全部worker失败时才抛错（[`controller.py:1596-1600`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/v2/inference_service/controller/controller.py#L1596-L1600)）；v1的`_run_request_on_all_servers`则以`request_timeout`作为客户端与单请求超时（[`remote_inf_engine.py:1505-1527`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/infra/remote_inf_engine.py#L1505-L1527)），默认值长达3600秒（[`cli_args.py:2625-2626`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/api/cli_args.py#L2625-L2626)），推理节点假死时训练线程会长时间阻塞。
- **后端abort与缓存语义依赖外部版本**：`pause_generation`对在途token的截断返回与prefix cache保留行为由目标集群上的SGLang或vLLM具体版本决定，需结合部署环境实测确认。

## 核验范围与相邻文章

本文全部源码引用与手算推导均基于[inclusionAI/AReaL](https://github.com/inclusionAI/AReaL) commit `f289b989bc5d1930d5c6d592d335e2ffaf8c2f01`的静态源码走读完成，未运行GPU训练或启动外部推理服务；文中提及的仓库算法文档性能数字（`prox_approx.md`的耗时与reward数据、`m2po.md`的256步稳定性）均来自上游作者报告。

相邻文章分工如下：AReaL整体架构与模块走读看[AReaL Code Walk Through](../code-walk-through_CN.md)；框架间异步训练机制横向对比看[16个开源RL框架的异步训练基础设施调研](../../async-rl-training-landscape/readme.md)；其他系统的partial rollout与软暂停路线看[部分rollout与软暂停](../../partial-rollout/readme.md)；AReaL V2的服务边界、权重更新控制面/数据面（含AWEX增量delta传输分支）看[AReaL V2：微服务化与权重更新](../v2-service/readme.md)；通用权重更新机制看[RLHF权重更新系统设计](../../sys-design/readme-1.md)。

收束成一句话：**AReaL把"旧数据"拆成了两笔可计算的账，准入侧用$(S+V+1)B$约束总量，损失侧用$\pi_\theta/\pi_{\text{prox}}$与$\pi_{\text{prox}}/\pi_{\text{behave}}$分别处理策略偏移和方差；服务端暂停在权重更新时中止在途生成，客户端再带前缀续生成，并用逐token版本把多段输出拼回同一条可训练的轨迹。**

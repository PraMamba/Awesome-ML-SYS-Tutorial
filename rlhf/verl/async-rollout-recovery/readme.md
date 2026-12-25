# verl异步rollout的恢复、版本准入与权重同步：一条64K CoT撞上权重更新之后

前段时间在改verl的异步rollout，我盯着一张时序图看了很久：一条64K的CoT正在rollout server上decode，训练端刚完成一步`update_actor`，`global_steps`从`v`变成`v+1`，权重同步请求马上就要发出去。此刻推理引擎手里有一条半成品轨迹，KV cache是按`v`的权重算出来的，已经生成的三万多token却又是实打实的算力成果。让它继续生成，后半段会在"旧KV前缀 + 新权重"的混合条件下采样；直接abort重来，三万多步decode算力就白白作废；等它跑完再同步，训练端和其余rollout副本又都被这条长尾卡住。

verl在vLLM的`pause_generation(clear_cache=...)`、`CheckpointEngineManager.update_weights()`和`FullyAsyncLLMServerClient.generate()`里都给出了明确处理路径。我想把这条路径从头到尾读一遍，搞清楚四个问题：已经生成的token到底保存在哪、恢复时重新算了什么、训练端怎么给这些跨版本轨迹算staleness、以及版本准入和IS校正分别在哪一层生效。此前我已经写过rollout的基础流程（[深入浅出理解verl源码（Rollout）](../multi-turn/code-walk-through/readme-2.md)）和HybridFlow的整体结构（[HybridFlow veRL原文浅析](../readme.md)）；Kimi K1.5那篇（[Kimi K1.5: Long Context RL的成功实践](../../partial-rollout/readme.md)）讲的是partial rollout的论文动机，跨框架的准入与权重回传对比在（[16个开源RL框架的异步训练基础设施横向调研](../../async-rl-training-landscape/readme.md)）里已经铺开。这篇聚焦verl当前源码里的异步恢复、版本准入与权重同步链路。

读法上我会按四步走：

1. 先把"一致性"拆成token级、轨迹级和样本准入级三层，并说清KV cache为什么不能跨权重版本复用；
2. 再用一条64K CoT的账，把四种处理策略（等待、丢弃、断点续传、断点续传加准入与IS）放在同一张表里比较；
3. 然后沿`abort → 保存token → 权重同步 → re-prefill → 续生成 → 入队 → 训练`走一遍真实调用链，核对版本标签和预算记账；
4. 最后看版本准入、staleness计数与IS/advantage的数学口径，以及权重同步本身的显存和带宽代价。

## 一、三层一致性与一个不可复用的KV cache

先把"轨迹一致"拆开。异步RL里大家嘴上说的是同一个词，代码里其实在处理三件不同的事。

**第一层是token级生成一致性**：第`t`个token是在前缀`x_{<t}`上采样出来的，而`x_{<t}`的KV cache由某套权重算出。如果采样第`t`个token时用的是`θ_{v+1}`，但`x_{<t}`的K/V仍是`θ_v`算的，那么虽然token的`logprob`被记成了`θ_{v+1}`的值，它条件化的"历史"却已经不是新权重所见过的那个历史。**这是KV cache必须随权重版本失效的根本原因**。

**第二层是轨迹级版本跨度**：一条轨迹可能被中断一次或多次，前缀由`θ_{v}`生成，后缀由`θ_{v+1}`甚至`θ_{v+2}`生成。verl用`min_global_steps`和`max_global_steps`记录这段跨度的两端，跨度定义为`max - min + 1`（源文件：[verl/trainer/ppo/v1/trainer_base.py第1902–1929行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L1902-L1929)的`trajectory_spans`）。跨度等于1表示整条轨迹在同一个权重版本上生成完；大于1就是一条"拼接轨迹"。

**第三层是样本准入级的staleness**：调度器在某个训练步`s`从缓冲区里取一条prompt，而这条prompt是在更早的`p`步被派发出去的。`s - p`越大，这条prompt的训练价值越旧，但它与trajectory内部是否拼接无关：一条完全没有被中断的轨迹，只要在队列里停留了足够久，同样会变成stale样本。**verl在准入层看的是`prompt_global_steps`，不是`min/max_global_steps`**，这一点很容易和"跨度"混在一起。

三层放在一条64K轨迹上，对应的元数据位置也不同：token级目前只有`rollout_log_probs`张量，没有per-token版本；轨迹级有`min_global_steps`/`max_global_steps`；样本级有`prompt_global_steps`标签。后文会看到，IS权重只吃第一层的`log_probs`，准入只吃第三层的`prompt_global_steps`，第二层的跨度主要进入监控指标。这个"账本分家"是理解verl恢复语义的钥匙。

### 1.1 为什么KV cache不能跨版本复用

考虑最简单的attention：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

当新权重写下`Q = x W_Q^{new}`，而历史`K = x_{<t} W_K^{old}`、`V = x_{<t} W_V^{old}`时，点积的query与key来自不同的表示空间，softmax的分布自然不再是任何一套完整权重的注意力分布；后面的V也还是旧权重算出的值。**KV cache不是可以随便拼接的"中间结果"，它绑定了产生它的那套权重**。

于是恢复一条被权重更新打断的轨迹时，只有两种数学上干净的做法：清空KV cache后用新权重对整个前缀重新prefill，或者把整条轨迹丢掉从头采样。verl选了前者：保存已生成token的ID与logprob，把"原始prompt + 已生成token"当作新的prompt重新提交给推理引擎，让新权重为整个前缀重建KV cache。这个过程在源码注释里叫`partial rollout resume`，在vLLM侧表现为一次普通的新请求，在协议上则是一次**re-prefill**。

这里有一个细节值得先记住：re-prefill会把前缀的KV重算成新权重，但推理引擎默认只返回新生成token的logprob，不返回prompt部分的logprob。因此恢复后的`rollout_log_probs`仍然是"前缀旧权重、后缀新权重"的拼接结果，除非额外打开`prompt_logprobs`并覆写前缀logprob。verl目前没有走覆写这条路，这也是后文讨论拼接轨迹的IS口径时绕不开的事实。

### 1.2 四种策略的演进路径

把"权重更新时有一条在途长轨迹"这件事放在桌面上，四种处理方案沿着"保留什么、重算什么"逐级演进：

| 策略 | 对KV cache的处理 | 对已生成token的处理 | 轨迹一致性 | 主要代价 | verl当前落点 |
| --- | --- | --- | --- | --- | --- |
| A. 等生成完成 | 保留 | 保留 | 整条轨迹同一旧版本 | 训练端与其它副本被长尾阻塞 | 同步`sync`模式的隐含行为：本轮全部生成完成才sleep再训练 |
| B. abort并丢弃 | 清空 | 丢弃 | 新请求整条新版本 | 已生成的decode算力归零 | `stop_reason="aborted"`且不重试时的结果；`partial_rollout=False`的路径 |
| C. abort、保存token、re-prefill续传 | 清空后整段重建 | 保存token ID/logprob，恢复时拼进prompt | 前缀旧版本、后缀新版本 | 重新prefill前缀；前缀logprob仍是旧版本 | `FullyAsyncLLMServerClient.generate()`的续传循环 |
| D. C加版本准入与IS | 同C | 同C，另记`min/max_global_steps` | 同C，训练端显式定价 | 准入需丢样本或等待；IS带来方差 | `ReplayBufferAsync`的`max_off_policy_threshold`与`rollout_correction` |

策略A最简单，但长CoT的尾延迟会把整个同步循环拉长；策略B在短序列上代价小，在64K场景下浪费的decode步数按小时计；策略C把"重算"限制在前缀prefill，把已经串行decode出来的前缀保留下来；策略D则承认C产生的是off-policy数据，于是在准入和损失两端分别做了约束。

有一个容易被忽略的取舍：**C省下的是已经生成的decode，不是prefill**。若一条64K轨迹在32K处被打断，重来要重新decode 64K；续传要re-prefill 33K再加decode剩余32K。若只看token数，两者都做了约64K的总计算；C的优势来自prefill是并行、decode是串行，以及已生成的32K有效前缀不再浪费。具体加速比取决于模型大小、TP配置和prefill吞吐，需要按实际部署测得。

## 二、场景与请求生命周期：谁在什么版本上生成

### 2.1 三种部署模式与三种V1训练器

verl用`RolloutMode`区分推理引擎与训练引擎的GPU关系（[verl/workers/rollout/replica.py第54–67行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/replica.py#L54-L67)）：`HYBRID`是同进程融合、按时间片切换；`COLOCATED`是同placement group不同进程、共享GPU；`STANDALONE`是独立GPU资源。与之对应，V1训练器有三种模式（配置入口[verl/trainer/config/ppo_trainer.yaml第227–290行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/ppo_trainer.yaml#L227-L290)，默认`trainer.use_v1=true`、`trainer.v1.trainer_mode=sync`）：

| 训练器模式 | 训练与rollout的关系 | 是否启用partial rollout续传 | 权重如何更新 | 源码依据 |
| --- | --- | --- | --- | --- |
| `sync` | 同进程共置（hybrid） | 否 | 每步生成结束后sleep，`update_weights`走`naive`后wake，无abort/resume | [trainer_sync.py第24–44行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_sync.py#L24-L44) |
| `colocate_async` | 同进程共置 | 是 | 每步`on_sample_end` abort+sleep，`on_step_end` `update_weights`再resume | [trainer_colocate_async.py第19–50行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_colocate_async.py#L19-L50) |
| `separate_async` | 训练与standalone rollout分离；可选把空闲的hybrid GPU借给rollout | 是 | standalone侧每步`update_weights`；hybrid侧按mode切换 | [trainer_separate_async.py第43–48行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L43-L48)、[第126–152行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L126-L152)、[第292–359行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L292-L359)、[第369–382行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L369-L382) |

这里已经能看出一个关键设计：**是否abort在途请求由训练器模式和`checkpoint_engine.backend`共同决定**。`sync`用`naive`后端，在生成完成后才同步，因此不需要中断；`colocate_async`/`separate_async`用非`naive`后端，`CheckpointEngineManager.update_weights()`才会进入abort路径。`separate_async`还在构造函数里直接断言`checkpoint_engine.backend != "naive"`（[第63–65行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L63-L65)），因为独立rollout服务器不可能通过同进程的CUDA IPC更新权重。

`separate_async`把"独立rollout"与"空闲hybrid"拆成了两套manager：`checkpoint_manager`管hybrid replicas，`standalone_checkpoint_manager`管独立rollout replicas（[第126–148行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L126-L148)）。训练步开始时，它可能先把hybrid从rollout模式切回trainer（`switch_to_trainer()`会`remove_replicas_from_balancer`、`abort_replicas`、`sleep_replicas`，[第377–382行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L377-L382)）；训练步结束时再对standalone同步权重（[第346–349行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L346-L349)），并根据收益判断是否把hybrid再借给rollout（[第292–359行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L292-L359)）。这套"借GPU"逻辑让64K长尾场景多了一个自由度：训练端空闲时，hybrid副本也能参与生成，而不是干等。

### 2.2 一条64K CoT的账

假设prompt长度为1K，response上限为64K，模型在生成到32K时训练端完成了一次更新。此时verl手里保留下来的东西只有：

- `TokenOutput.token_ids`：长度为32K的token ID列表；
- `TokenOutput.log_probs`：与该32K前缀对应的采样logprob列表（打开`calculate_log_probs`时）；
- 可选的`routed_experts`（MoE routing replay时按token记录）；
- `num_preempted`、`num_cached_tokens`等元信息。

**KV cache不会保留**：vLLM的`pause_generation(clear_cache=True)`与SGLang的`flush_cache()`都会把它释放或作废。以70B、80层、GQA下8个KV head、head_dim=128、BF16来估算，每个token的KV占用约为`2 × 80 × 8 × 128 × 2 B = 320 KiB`，32K token约10 GiB，64K token约20 GiB（按公开公式和上述参数作量级估算）。相比之下，32K个Python `int`/`float`的列表（每个元素都是对象加指针）大约是MB级；按紧凑数组4 B一个算，只有128 KiB。**保存token的成本与保存KV的成本相差四个数量级，这就是verl选择"存token、不存KV"的第一性理由**。

恢复时，请求会变成`prompt_ids + 已生成token_ids`，长度约33K。若模型为70B，按prefill FLOPs粗略公式`2 × P × L`估算，多出来的32K前缀约为`2 × 70e9 × 32768 ≈ 4.6e15 FLOPs`；这个估算用来衡量重算的量级，端到端耗时还取决于具体硬件的prefill算力利用率。真正能确定的语义事实是：这32K个位置的KV会被新权重完整重算，而它们的`rollout_log_probs`不会被重写。

### 2.3 请求生命周期与版本标签

把一次64K CoT在32K处撞上`update_weights(global_steps=v+1)`的续传放进整条链路，四个组件在六个时间阶段上的协同与同步气泡如下：

<div align="center">
  <img src="./pics/rollout-weight-sync-timeline.svg" alt="verl异步Rollout权重同步与64K CoT续传时序图" width="100%">
</div>

这条链路上的版本标签有三处，分别由不同层写入：推理服务器在每次`generate()`返回时把当前`self.global_steps`放进`extra_fields`；`LLMServerClient.generate()`用`setdefault`补上`min_global_steps`/`max_global_steps`；`FullyAsyncLLMServerClient.generate()`在续传循环里取首尾尝试的`global_steps`，最后写回`final_output.extra_fields`（[verl/workers/rollout/llm_server.py第152–154行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L152-L154)、[第315–319行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L315-L319)、[第339–342行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L339-L342)）。**`global_steps`在这里就是权重版本号，每调用一次权重同步就会推进一格**，不存在单独的`param_version`字段。

`AgentLoopWorkerTQ._agent_loop_postprocess()`随后把这些字段写进TransferQueue的tag：`global_steps`是"样本从dataloader取出的步数"，`min_global_steps`/`max_global_steps`是"生成起止权重版本"（[verl/trainer/ppo/v1/agent_loop_tq.py第205–220行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/agent_loop_tq.py#L205-L220)）。到了`ReplayBuffer`，又是一套以`prompt_global_steps`为中心的准入逻辑。下面按执行顺序，先看权重同步怎么打断请求。

## 三、工程代码（一）：权重同步如何打断在途请求

### 3.1 `CheckpointEngineManager.update_weights()`的八步

`CheckpointEngineManager`是训练侧和推理侧之间的编排器，它把"打断、释放、建组、传权重、收尾、恢复"压进一个方法里（[verl/checkpoint_engine/base.py第504–557行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/base.py#L504-L557)）：

```python
async def update_weights(self, global_steps: int = None):
    if self.backend == "naive":
        ray.get(self.actor_wg.update_weights(global_steps=global_steps, mode=self.backend))
        return {}

    # 1. abort and save all unfinished requests for partial rollout
    await self.abort_replicas()

    # 2. create a temporary worker group for all replicas
    workers = []
    for replica in self.replicas:
        workers.extend(replica.workers)
    rollout = RayWorkerGroup(worker_handles=workers, ray_cls_with_init=RayClassWithInitArgs(cls=_worker_cls))
    actor_wg = self.actor_wg

    # 3. release kv_cache before weight sync (weights stay in place)
    await self.release_kv_cache_replicas()

    # 4. build process group
    self.build_process_group(rollout)

    # 5. update weights of all workers
    results = ray.get(
        actor_wg.update_weights(global_steps=global_steps, mode=self.backend)
        + rollout.update_weights(global_steps=global_steps)
    )
    ...
    # 6. finalize all workers
    # 7. restore kv_cache after weight sync
    # 8. resume all unfinished requests for partial rollout
```

这段代码的信息量主要在第1、3、7、8步的顺序：**先abort在途请求，再释放KV cache，然后才建通信组、传权重；传完先恢复KV cache，最后才允许新的生成请求进来**。第2步的临时`RayWorkerGroup`把所有replica的worker聚合起来，是为了让`build_process_group()`能一次性建立训练侧与全部推理侧之间的通信拓扑；第5步同时发起训练侧的`send_weights`和推理侧的`receive_weights`，两侧在通信组上配对。

`naive`分支没有abort/resume，这是同步模式能在生成完成后再同步的原因，也解释了为什么`sync`模式天然不会产生拼接轨迹。对非`naive`后端，`abort_replicas()`和`resume_generation_replicas()`分别在[第477–484行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/base.py#L477-L484)做`asyncio.gather`广播。当前实现里`sleep_replicas()`会无条件sleep所有replica（[第466–469行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/base.py#L466-L469)），通常由训练器在`on_sample_end`等时机调用，而非`update_weights()`内部。

### 3.2 vLLM侧：先关提交门，再abort，再清缓存

`vLLMHttpServer.abort_all_requests()`的实现（[verl/workers/rollout/vllm_rollout/vllm_async_server.py第932–987行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L932-L987)）比一句`pause_generation`多了一个容易踩坑的细节：

```python
# Close the gate first, then let admissions already past it land, so the pause
# below actually covers them.
self._submission_paused = True
self._resume_event.clear()
deadline = time.monotonic() + _GATE_BARRIER_TIMEOUT_S
while self._admitting > 0:
    ...
    await asyncio.sleep(0.01)

request_ids = list(self.engine.output_processor.request_states.keys())
await self.engine.pause_generation(
    wait_for_inflight_requests=False,
    clear_cache=reset_prefix_cache,
)
```

`generate()`在真正调用`engine.generate()`之前会先检查`_submission_paused`，并在通过门后把`_admitting`加一（[第660–665行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L660-L665)）。abort先关门、再等已经越过门的请求落地，然后才调用`pause_generation`。若无这道门，一个刚被`generate()`接受、还没进入vLLM `request_states`的请求可能逃过本次pause，等权重换完才被调度，结果就是"新请求用旧KV或旧请求用新权重"的混合状态。**这个barrier把"abort覆盖全部在途请求"从概率事件变成确定性事件**，也说明异步rollout的正确性大量依赖这种紧凑的状态机。

`pause_generation`的注释写明了它会做四件事：设置paused状态、abort全部在途请求、等待drain、在`clear_cache=True`时清理prefix与mm cache。其中`EngineCore._reset_caches`默认还会`reset_connector=True`，把外接KV store（如MooncakeStoreConnector）里按旧权重算出的条目一并作废。关于多节点replica的门控行为，源码里有一处不对称：`abort_all_requests()`在`node_rank != 0`时直接返回（[第950–951行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L950-L951)），不会关门；只有`resume_generation()`在`node_rank != 0`检查之前先把`_submission_paused`置回false并`_resume_event.set()`（[第999–1003行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L999-L1003)），因为只有node rank 0持有`AsyncLLM`引擎对象并承接实际生成入口。

### 3.3 SGLang侧：`pause_generation(mode="abort")`

SGLang的实现更短：`abort_all_requests()`调`tokenizer_manager.pause_generation(PauseGenerationReqInput(mode="abort"))`，`resume_generation()`调`continue_generation`，清缓存走`flush_cache()`（[verl/workers/rollout/sglang_rollout/async_sglang_server.py第728–736行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/sglang_rollout/async_sglang_server.py#L728-L736)、[第527–529行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/sglang_rollout/async_sglang_server.py#L527-L529)）。语义与vLLM对齐：先暂停并中止在途请求，再让引擎在继续生成时接受新请求。至于abort后引擎内部如何回收running batch的KV，属于SGLang scheduler内部实现，本文不展开。

### 3.4 KV cache的两次释放与prefix cache的失效

权重同步期间对KV的处理并不是简单休眠。`CheckpointEngineManager.update_weights()`用的是`release_kv_cache_replicas()`/`resume_kv_cache_replicas()`，对应replica的`release_kv_cache()`/`resume_kv_cache()`（[verl/workers/rollout/replica.py第285–291行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/replica.py#L285-L291)）。在vLLM侧，这两个方法通过`engine.sleep(level=...)`后`wake_up(tags=["weights"])`、再`wake_up(tags=["kv_cache"])`来实现（[vllm_async_server.py第876–893行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L876-L893)）：

```python
async def release_kv_cache(self):
    """Free the kv_cache pool for the duration of a weight sync."""
    if self.node_rank != 0 or not self.config.free_cache_engine:
        return
    if self.rollout_mode == RolloutMode.COLOCATED:
        return
    await self.engine.sleep(level=self._resolve_sleep_level())
    await self.engine.wake_up(tags=["weights"])

async def resume_kv_cache(self):
    if self.node_rank != 0 or not self.config.free_cache_engine:
        return
    if self.rollout_mode == RolloutMode.COLOCATED:
        return
    await self.engine.wake_up(tags=["kv_cache"])
    await self.engine.reset_prefix_cache(reset_connector=True)
```

这里的sleep level按模型和硬件能力动态决定，`_resolve_sleep_level()`（[第1248–1264行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1248-L1264)）在MTP rollout、LoRA adapter或torch NPU场景返回1（只释放KV，保留权重），否则返回2（KV与权重都释放）。原因写在注释里：MTP drafter权重由vLLM初始化、不能保证被actor权重同步恢复；LoRA只更新adapter，保留base权重才有意义；NPU后端不支持level 2。`resume_kv_cache()`末尾的`reset_prefix_cache(reset_connector=True)`再次强调：即使KV内存被重新分配，任何按旧权重命中的prefix cache或外接KV store条目都必须丢掉，否则会重新引入"旧KV + 新权重"的问题。

Hybrid模式还有一条`sleep_replicas()`路径：训练开始前让推理引擎`sleep(level)`释放显存，训练结束后再`wake_up(tags=["kv_cache","weights"])`（`_get_wake_up_tags()`默认返回这两个tag，[第1244–1246行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L1244-L1246)）。`wake_up()`同样在两种模式下都调用`reset_prefix_cache(reset_connector=True)`（[第837–850行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L837-L850)）。这些调用说明verl按部署模式、LoRA/MTP能力和同步后端把KV cache管理拆成了若干条路径。

### 3.5 同步路径里的显存交接

同步模式（`naive`）不走abort/resume，而是在`ActorRolloutRefWorker.update_weights()`里做一次显存交接（[verl/workers/engine_workers.py第767–820行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine_workers.py#L767-L820)）：先`set_expandable_segments(False)`、`aggressive_empty_cache()`，再`rollout.resume(tags=["weights"])`恢复推理权重内存，调用`rollout.update_weights(...)`写入参数，随后在需要时把actor参数offload到CPU，最后`rollout.resume(tags=["kv_cache"])`恢复KV池，并把`set_expandable_segments(True)`打开。

这里的`set_expandable_segments(False)`是给vLLM留出精确可用显存空间的措施：PyTorch分配器在expandable segments模式下会保留可扩展段，vLLM据此计算KV池大小时容易误判。同步模式下同时会有"训练侧参数 + 推理侧权重 + 分块传输临时内存"三份内存的短暂重叠（`naive`路径不含NCCL的4 GiB双缓冲），所以训练侧会尽量offload、清缓存；异步模式下则走`CheckpointEngineManager`，由`release_kv_cache`释放KV、NCCL或其它后端原地覆写权重，训练侧与推理侧不再共享同一组GPU。

## 四、工程代码（二）：已生成的token如何续上

### 4.1 `FullyAsyncLLMServerClient.generate()`的续传循环

恢复逻辑真正发生的地方是`verl/workers/rollout/llm_server.py`的`FullyAsyncLLMServerClient.generate()`（[第216–343行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L216-L343)）。它是`LLMServerClient`的子类，只在需要resume的客户端上启用；V1的`colocate_async`和`separate_async`都通过`get_client(client_cls=FullyAsyncLLMServerClient)`拿到它，`sync`模式则用普通`LLMServerClient`（[verl/trainer/ppo/v1/trainer_colocate_async.py第26–28行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_colocate_async.py#L26-L28)、[trainer_separate_async.py第180–182行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L180-L182)）。

核心循环如下（节选自[verl/workers/rollout/llm_server.py第281–343行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L281-L343)，省略了多模态参数转发）：

```python
while True:
    # 1. generate tokens
    output = await super().generate(
        request_id=request_id,
        prompt_ids=prompt_ids + final_output.token_ids,
        sampling_params=sampling_params,
        ...
    )

    # 2. merge output into final_output
    final_output.token_ids.extend(output.token_ids)
    if output.log_probs is not None:
        final_output.log_probs.extend(output.log_probs)
    ...
    final_output.stop_reason = output.stop_reason

    # update model weights version
    global_steps = output.extra_fields.get("global_steps", None)
    if min_global_steps is None:
        min_global_steps = global_steps
    max_global_steps = global_steps

    # 3. update max_new_tokens
    if original_max_tokens is not None:
        sampling_params[limit_key] = original_max_tokens - len(final_output.token_ids)
        if len(final_output.token_ids) >= original_max_tokens:
            final_output.stop_reason = "length"
            break

    # 4. check stop reason
    should_retry = True
    if hasattr(self.config, "async_training") and not self.config.async_training.partial_rollout:
        should_retry = False
    if output.stop_reason not in ("aborted", "abort") or not should_retry:
        break
    await asyncio.sleep(1)
```

这段循环把"续传"拆成四个动作，每个动作都对应一个具体的边界条件：

1. **重发时把已生成token拼回prompt**：`prompt_ids + final_output.token_ids`会变成下一轮请求的prompt，推理引擎因此对整个前缀做re-prefill，再用新权重从断点继续。注意这里拼的是`token_ids`，不是KV；断点位置由当前`len(final_output.token_ids)`隐式表示。
2. **只追加、不覆写logprob**：`final_output.log_probs.extend(output.log_probs)`保留第一轮前缀的旧logprob，新生成部分追加在后。即使引擎在re-prefill时已经用新权重算过前缀，返回值里也只有新token的logprob，所以"token的rollout_log_prob记录的权重版本"在一条拼接轨迹里就是分段的。
3. **跟踪首尾版本**：第一次尝试的`global_steps`记为`min_global_steps`，之后每次覆盖`max_global_steps`。这里的`min`/`max`是"本次请求跨越的权重版本两端"，不是"最小/最大logprob"。
4. **预算与停止条件**：`sampling_params[limit_key]`（`max_tokens`或`max_new_tokens`）每轮被改写为`original_max_tokens - len(final_output.token_ids)`；若累计token达到上限，直接以`stop_reason="length"`收尾；只有在`stop_reason`是`aborted`/`abort`且允许重试时才继续。

最后一条里有个很关键的分叉：V1训练器的`config`里没有`async_training`键，因此`should_retry`恒为真；只有在`fully_async_policy`这类显式配置了`async_training.partial_rollout=False`的路径上，abort才会被当作最终停止，样本被丢弃。**换句话说，V1的异步模式把"abort后续传"当成了默认语义，不需要额外的resume开关**，这和旧式`partial_rollout`配置项的语义不同。

### 4.2 预算为什么必须由客户端钉住

续传循环有一个很容易忽略的账：如果调用方没有显式传`max_tokens`，vLLM服务器的默认预算按`min(response_length, prompt_length + response_length - len(prompt_ids))`算（[vllm_async_server.py第599–615行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L599-L615)）。第一轮prompt只有1K，默认预算就是64K；到了第二轮，prompt变成33K，服务器看到`len(prompt_ids)`变长，会把已经生成的32K当成prompt消耗，从而再给出接近64K的预算，整条响应的总长度就会超出`response_length`。`FullyAsyncLLMServerClient`在进入循环前用`_configured_response_length()`读到配置的`response_length`，把`limit_key`钉成`max_tokens`并把`original_max_tokens`设为`response_length`（[第204–214行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L204-L214)、[第245–266行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/llm_server.py#L245-L266)），这样每轮只授予"剩余额度"，累计长度就不会溢出。

[tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py#L14-L30)正是围绕这件事写的测试：它用一个不会输出EOS的`FakeRolloutServer`每2000 token触发一次abort，断言多次续传后总长度仍`<= response_length`，且各轮授予的预算正好等于`RESPONSE_LENGTH`（[第14–30行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py#L14-L30)、[第121–135行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/workers/rollout/test_llm_server_response_length_cap_on_cpu.py#L121-L135)）。测试注释还指出，当prompt远短于`prompt_length`时，未使用的prompt预算最容易泄漏进response，这也是为什么"靠模型自然EOS"的配置不容易暴露这个bug。这个CPU契约测试把客户端与服务端的预算算术完全对齐。

### 4.3 服务器为什么返回"空输出 + aborted"

在vLLM侧，`generate()`会在`final_res.outputs`为空时直接返回`TokenOutput(token_ids=[], stop_reason="aborted")`（[vllm_async_server.py第690–701行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L690-L701)）；若`finish_reason == "abort"`，则`stop_reason`设为`"aborted"`（[第720–728行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/vllm_rollout/vllm_async_server.py#L720-L728)）。这意味着abort可能恰好发生在"请求还没产出任何token"时，客户端会拿到一个空输出加`aborted`，续传循环会用原始prompt重新发起；若已经产出了部分token，`final_res.outputs[0].token_ids`就会带回来，客户端把它们拼进下一轮prompt。源码注释把这个分支写成"outputs may be empty. Return empty results with stop_reason="aborted" instead of crashing"，说明这是一个线上真实会触发的边界情况。

SGLang侧的`generate()`同样在`extra_fields`里放`global_steps`，并把`finish_reason`直接作为`stop_reason`返回（[async_sglang_server.py第699–722行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/rollout/sglang_rollout/async_sglang_server.py#L699-L722)）；abort的finish reason是否落成`"abort"`取决于SGLang返回值，因此`FullyAsyncLLMServerClient`同时接受`"aborted"`和`"abort"`两个字符串。这种大小写/命名不统一的兼容，也是读跨引擎代码时很典型的小细节。

### 4.4 恢复之后，哪些东西仍然是旧的

把上面几步合起来，一条被续传过的轨迹在训练端的真实状态是：

| 属性 | 前缀token（1..k） | 后缀token（k+1..N） |
| --- | --- | --- |
| 采样时的权重版本 | `θ_v` | `θ_{v+1}`（可能多次中断，取最后一次） |
| re-prefill后KV的计算权重 | `θ_{v+1}`（恢复时新算） | `θ_{v+1}` |
| `rollout_log_probs`记录的版本 | `θ_v` | `θ_{v+1}`（或更晚） |
| 是否保存了拼接点`k` | 代码里没有显式字段，只能通过`len(output.response_ids)`在恢复瞬间得知 | 不适用 |

这张表是最值得记住的地方：**恢复之后，KV已经统一到新权重，但`rollout_log_probs`没有统一**。训练端拿到的`rollout_log_probs`是一条分段策略的产物，而`old_log_probs`（在decoupled模式下）是用训练侧当前或锚定权重对整条序列重新前向得到的。两者一相减做IS，得到的就是"整条序列一个当前anchor对分段rollout"的比，而不是逐token版本对齐的比。

还有一个更隐蔽的后果是拼接点丢失。恢复瞬间的`output.response_ids`长度就是断点`k`，但代码没有把它写进最终输出的字段；最终`TokenOutput`只留下首尾版本和整条token/logprob。若想按段做IS，或者在bypass模式下对前缀做mask，都需要额外的per-token版本向量或拼接点；当前协议没有提供。verl选择把拼接带来的不一致交给准入、PPO clip和整体IS去约束，而不是维护segment-level的版本向量。

### 4.5 进程级恢复是另一条链路

还要区分"权重更新中断后的续传"与"训练进程重启后的恢复"。前者发生在同一轮训练内，由`FullyAsyncLLMServerClient`在请求级处理；后者由`TransferQueue`的checkpoint与`PPOTrainer._reissue_inflight_prompts()`处理（[verl/trainer/ppo/v1/trainer_base.py第872–918行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L872-L918)）。

`_reissue_inflight_prompts()`会扫描TransferQueue中状态为`pending`/`running`的prompt group，清掉这些group的旧轨迹，把`global_steps`重新写成当前步，再以`pending`状态重新交给`agent_loop_manager.generate_sequences`。它不保留部分token，也不尝试跨重启续传；已经完成的trajectory会按原样恢复，未完成的prompt从头再来。`_save_checkpoint()`在异步模式下会把TransferQueue状态一起存到`global_step_*/transfer_queue`，并在恢复时`tq.load_checkpoint`（[第973–979行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L973-L979)）。这条链路解决的是"进程挂了怎么办"，与"权重更新了怎么办"是两套恢复语义，不要混在一起读。

## 五、工程代码（三）：版本准入与staleness的数学口径

### 5.1 三个版本字段与两种"旧"

V1的版本记账里，有三个名字很像、含义不同的东西：

- `global_steps`：当前训练步，也是当前权重版本。每次训练step结束，`update_weights(self.global_steps)`把它传给推理服务器；服务器在生成结果里带回它。
- `prompt_global_steps`：一个prompt group被派发（从dataloader取出、提交给AgentLoop）时的`global_steps`。`AgentLoopWorkerTQ`在启动时写入tag（[verl/trainer/ppo/v1/agent_loop_tq.py第205–220行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/agent_loop_tq.py#L205-L220)），`ReplayBuffer._sync_metadata_from_transfer_queue()`从tag里读出来（[replay_buffer.py第195–208行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L195-L208)）。
- `min_global_steps`/`max_global_steps`：这条轨迹实际生成时首尾用到的权重版本，用来计算trajectory span。

准入用的是第二个字段`prompt_global_steps`，不是`min_global_steps`/`max_global_steps`。这意味着一条prompt在队列里停留了9个版本，即使其中某个session在最后一个版本才开始生成，它的准入年龄仍按派发步数算；反过来，一条prompt是刚派发的、但生成过程跨了多个版本，它的准入年龄并不大，跨度会体现在`trajectory_spans`指标里。**准入把"等太久"和"生成得断断续续"当成了两件事，分别用两个字段和两套指标度量**。

把第4.4节的拼接张量状态与这一章要展开的准入、监控和IS校正拼到同一张视图里，三条账本的分流关系如下：

<div align="center">
  <img src="./pics/version-tagged-buffer-layout.svg" alt="verl拼接轨迹张量布局与TransferQueue三层版本账本分流图" width="100%">
</div>

### 5.2 准入阈值：`drop`与`wait`

`ReplayBufferAsync`是V1异步训练的采样器（[verl/trainer/ppo/v1/replay_buffer.py第503–598行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L503-L598)）。它从`trainer.v1.sampler`读取两个配置：`max_off_policy_threshold`（默认8）和`max_off_policy_strategy`（默认`drop`，可选`wait`），配置位置在[verl/trainer/config/ppo_trainer.yaml第281–290行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/ppo_trainer.yaml#L281-L290)。对应的判据是：

```python
# ReplayBufferAsync._stale_terminal_keys
if global_steps - prompt_global_steps.get(uid, global_steps) + 1 > self.max_off_policy_threshold
```

即**版本跨度**`span = current_step - prompt_step + 1`，`drop`策略在`span > threshold`时把已经terminal的prompt group驱逐出buffer。

`wait`策略的判据在[_has_enough_samples()](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L530-L545)里：

```python
if self.max_off_policy_strategy == "wait":
    for key in self.pending_keys[partition_id] | self.running_keys[partition_id]:
        prompt_global_steps = self.prompt_global_steps[partition_id][key]
        if (global_steps - prompt_global_steps + 1) >= self.max_off_policy_threshold:
            return False
```

同样的`span`公式，`drop`用`>`，`wait`用`>=`，而且`wait`看的是仍在`pending`/`running`的prompt，不只是已经terminal的组。两者做的是不同的事：`drop`是"超龄就扔掉，腾出空间给新样本"，`wait`是"只要还有样本快要超龄，就停一会儿，等它跑完再训练，不要丢"。这个off-by-one的差异看起来像笔误，但语义上可以解释：`drop`要等一个组真正超过阈值才丢弃，而`wait`要在它即将达到阈值时就刹车，避免它刚变成stale就被采样。**`wait`更偏向"不丢数据"，代价是训练端可能空等；`drop`更偏向"不阻塞"，代价是丢弃已经算出来的轨迹**。

`_select_prompt_uids()`在可选组里按`prompt_global_steps`升序排序后取前`batch_size`个（[第372–381行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L372-L381)），也就是**优先训练最老的样本**。这和上面的`drop`/`wait`准入规则配合起来，形成一个"先到先服务"的软队列：旧样本优先被消费，超龄样本被驱逐或被等待。`sample()`在`drop`模式下还会断言被选中的prompt的span都不超过阈值（[第589–596行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L589-L596)），防止在"跨批次"的竞态里把stale组放进训练。同步模式的`ReplayBuffer`基类不覆写`_stale_terminal_keys`，`_terminal_eviction_reasons`返回空stale集合（[第306–323行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L306-L323)），所以`max_off_policy_strategy`对sync训练器是no-op；只有`ReplayBufferAsync`真正做staleness淘汰。

### 5.3 两个口径：`span`与`trajectory_staleness`

很多人会把"轨迹跨了几个版本"和"轨迹落后当前策略几个版本"混为一谈。verl在`_compute_metrics()`里把两者同时打了出来（[verl/trainer/ppo/v1/trainer_base.py第1902–1929行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L1902-L1929)）：

```python
trajectory_spans = max_global_steps - min_global_steps + 1
trajectory_staleness = (global_steps - 1) - max_global_steps
trajectory_staleness_worst = (global_steps - 1) - min_global_steps
```

这里的`global_steps`是当前训练步，而权重是在每一步结束才同步的，所以进入第`s`步训练时，最新可用权重版本是`s-1`。`trajectory_staleness`用最新权重版本减去该轨迹最后使用的版本，衡量"这条轨迹最晚的部分落后了多远"；`trajectory_staleness_worst`减去`min_global_steps`，衡量"最老的部分落后了多远"。`trajectory_spans`则是轨迹内部跨越的版本数，与当前时间无关。

拿一个具体例子：prompt在第10步派发，当前训练步是14，轨迹在第12、13步各生成了一段。则`span = 14 - 10 + 1 = 5`，准入看的是5；`trajectory_spans = 13 - 12 + 1 = 2`；`trajectory_staleness = (14 - 1) - 13 = 0`；`trajectory_staleness_worst = 13 - 12 = 1`。若当前步已经走到20，轨迹仍是[12, 13]，则`span = 20 - 10 + 1 = 11 > 8`，`drop`会驱逐这条prompt；但`trajectory_spans`仍是2，`trajectory_staleness = 19 - 13 = 6`，worst = 7。可以看到：**准入年龄包含派发步与等待时间，trajectory span只描述生成时的拼接程度，trajectory staleness描述轨迹最晚/最早部分离当前权重的距离**。三个数回答三个不同问题，不能拿其中一个去替代另一个。

`ReplayBufferAsync`的驱逐指标也按span记：`_evict_terminal_groups()`会算`global_steps - prompt_global_steps + 1`的mean/max/min，写到`training/off_policy/evicted_samples_staleness/*`（[第348–361行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/replay_buffer.py#L348-L361)）。这些指标给的是"被丢掉的样本有多旧"，而`trajectory_*`给的是"留下来的样本生成得有多碎、落后多远"，两者正好覆盖准入与训练两端。

### 5.4 旧版`fully_async_policy`的另一套口径

仓库里还保留着`verl/experimental/fully_async_policy/`这套更早的完全异步实现。它的staleness口径与V1不一样：没有`max_off_policy_threshold`的逐组准入，而是用`async_training.staleness_threshold`（默认0.1）和`max_required_samples`做流量控制（[fully_async_ppo_trainer.yaml第9–23行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/config/fully_async_ppo_trainer.yaml#L9-L23)；[fully_async_rollouter.py第491–506行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/fully_async_rollouter.py#L491-L506)）：

```python
self.max_required_samples = int(
    self.required_samples
    * (self.staleness_threshold + 1)
    * self.config.async_training.trigger_parameter_sync_step
)
```

rollout端在每次参数变化后把`staleness_samples`重置为"当前active tasks数 + 队列长度"（[第594–625行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/fully_async_rollouter.py#L594-L625)），当队列满或`staleness_samples >= max_required_samples`时暂停生成（[第1142–1164行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/fully_async_rollouter.py#L1142-L1164)）。Trainer端只统计`stale_trajectory_processed`：按`max_global_steps`与`current_param_version`的差`>= 1`计数（[fully_async_trainer.py第1033–1046行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/fully_async_trainer.py#L1033-L1046)），并记录`partial_ratio`、`max_partial_span`等（[detach_utils.py第151–172行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/fully_async_policy/detach_utils.py#L151-L172)）。这套逻辑更接近"限流 + 监控"：它控制rollouter不要跑得比trainer太远，但不按样本年龄逐组淘汰，也不把staleness直接塞进loss。V1的`ReplayBufferAsync`则把准入显式化，并给了`drop`/`wait`两种策略；两套实现同时存在，读代码时要先确认自己看的是哪一条入口。

### 5.5 IS、advantage与拼接轨迹的记账

准入决定"哪些样本能进训练"，IS决定"进来的旧样本在损失里值多少"。verl的`rollout_correction`配置在[verl/trainer/config/algorithm/rollout_correction.yaml](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/algorithm/rollout_correction.yaml#L1-L28)里，默认`rollout_is: null`、`rollout_rs: null`、`bypass_mode: false`；也就是说，**默认并不启用IS权重**，要不要给off-policy数据加权由实验配置决定。

在V1的`PPOTrainer._compute_advantage()`中，先做KL惩罚（若`use_kl_in_reward`），再做rollout correction，最后才计算advantage（[verl/trainer/ppo/v1/trainer_base.py第1685–1744行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L1685-L1744)）：

```python
rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
rollout_correction = (
    rollout_corr_config is not None and "rollout_log_probs" in data.batch and not bypass_recomputing_logprobs
)
if rollout_correction:
    data, is_metrics = compute_rollout_correction_and_add_to_batch(data, rollout_corr_config)
    metrics.update(is_metrics)

data = compute_advantage_for_multi_trajectories(...)
```

`compute_rollout_correction_and_add_to_batch()`先在`compute_rollout_correction_and_rejection_mask()`里算`log_ratio = old_log_prob - rollout_log_prob`（[rollout_corr_helper.py第848–849行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/rollout_corr_helper.py#L848-L849)），再按配置算IS权重和拒绝采样mask。IS权重支持两种粒度：

- `token`：逐token `exp(clamp(log_ratio, -20, 20))`，截断到`rollout_is_threshold`（默认2.0）；若阈值写成`"lower_upper"`字符串，则走IcePop，落在区间外权重置0；
- `sequence`：先对response token求`log_ratio`之和，再取exp并broadcast回每个token，同样做TIS/IcePop；
- 无论哪种粒度，权重在返回前都会`detach()`，因为它改变的是测度，不应把梯度带进IS比率本身；只有打开`rollout_is_batch_normalize`时才再做一次按batch的均值归一化。

拒绝采样是另一套硬阈值：它同样先把`log_ratio`裁剪到`[-20, 20]`（`SAFETY_BOUND = 20.0`，[第75行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/rollout_corr_helper.py#L75)、[第262–265行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/rollout_corr_helper.py#L262-L265)），再用`token_k1`（`-log_ratio_safe`）、`token_k2`（`0.5 log_ratio_safe^2`）、`token_k3`（`exp(log_ratio_safe) - 1 - log_ratio_safe`）三种散度估计，支持token级、`seq_sum`、`seq_mean`、`seq_max`等聚合方式；多个`rollout_rs`选项用逗号分隔，最终mask取交集，并把`response_mask`中不通过的token置0（[rollout_corr_helper.py第240–413行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/rollout_corr_helper.py#L240-L413)）。**这意味着拒绝采样不仅影响损失权重，还会改变`response_mask`，从而改变后续advantage和聚合时所用的有效token数**；这一点比IS权重更"硬"，也更容易影响训练信号。

IS权重最终被写进`rollout_is_weights`，由`_update_actor()`所在的`ppo_loss()`传给policy loss。[verl/workers/utils/losses.py第85–112行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/utils/losses.py#L85-L112)会把`rollout_is_weights`从`data`里取出并传给`policy_loss_fn`；以`vanilla`为例，`compute_policy_loss_vanilla()`在算出PPO的`pg_losses`之后乘上它（[verl/trainer/ppo/core_algos.py第1363–1365行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/core_algos.py#L1363-L1365)）：

```python
# Apply rollout correction weights if provided
if rollout_is_weights is not None:
    pg_losses = pg_losses * rollout_is_weights
```

也就是说，在V1的RL路径里，**rollout correction是在"policy loss的per-token loss张量"这一层合并的，而不是在advantage层合并**；advantage由`compute_advantage_for_multi_trajectories()`按奖励/价值算出来，IS只负责给每个token的loss加权。`bypass_mode=True`走的是另一条路：在`_compute_old_log_prob()`里直接把`rollout_log_probs`赋给`old_log_probs`，省掉训练侧重算（[trainer_base.py第1576–1590行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L1576-L1590)），此时PPO的`ratio = π_θ / π_rollout`本身就要承担IS的角色，`rollout_correction`不再重复加权。若使用`use_kl_in_reward`，`apply_kl_penalty()`用的是`old_log_probs`与`ref_log_prob`（[verl/trainer/ppo/ray_trainer.py第100–102行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/ray_trainer.py#L100-L102)），因此在bypass模式下KL reward也会基于混合版本的rollout logprob计算，而decoupled模式下`old_log_probs`来自训练侧重算。

现在把拼接轨迹代进去看：

| 情形 | `rollout_log_probs` | `old_log_probs` | IS权重/PPO ratio的含义 |
| --- | --- | --- | --- |
| Decoupled + 无rollout correction | 前缀旧版本、后缀新版本的混合 | 训练侧对整条序列重算 | PPO ratio是当前权重对训练anchor的比，拼接不直接进入ratio；`rollout_log_probs`只用于诊断 |
| Decoupled + token IS | 同上 | 同上 | 每个token的`old / rollout`是"anchor对混合rollout"的比；前缀与后缀的分母来自不同版本，但各自独立截断，不会连乘 |
| Decoupled + sequence IS | 同上 | 同上 | 先对整条序列的`log_ratio`求和再取exp，等于把前缀旧版本和后缀新版本的比率连乘，得到的是一个不存在的"混合策略"的序列级权重 |
| Bypass | 同上 | 直接等于`rollout_log_probs` | PPO ratio的分母就是混合策略，前缀token与后缀token的基线版本不同 |
| Bypass + KL in reward | 同上 | 同上 | KL reward的`old_log_probs`也变成混合版本，KL惩罚在拼接点两侧的参照不同 |

在`separate_async`的decoupled模式下，`_compute_old_log_prob()`还做了一层"锚定"：在一个`parameter_sync_step`周期的循环里（`for trigger_idx in range(self.parameter_sync_step):`，[trainer_base.py第535–536行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_base.py#L535-L536)），当`self.local_trigger_step == 0`时把当前权重保存到CPU并直接计算`old_log_prob`，在`self.local_trigger_step >= 1`时先将当前权重暂存到CPU、`restore_model_from_cpu(0)`恢复周期起点权重来计算`old_log_prob`，算完再恢复当前权重并清理临时备份（[trainer_separate_async.py第154–178行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/v1/trainer_separate_async.py#L154-L178)）。这样同一个`parameter_sync_step`周期内所有trigger step的`π_old`都是周期开始时的同一套权重，不会因为步间参数更新而漂移；代价是每步多了CPU存取和一次模型恢复。这个细节和拼接轨迹的关系是：**它保证了decoupled模式下`old_log_probs`的版本一致性，但不改变`rollout_log_probs`的分段事实**。

### 5.6 哪些偏差是IS修不掉的

把上面的机制收拢一下，拼接轨迹上至少有三类偏差，IS只能覆盖其中一部分：

1. **动作分布偏移**：`rollout_log_probs`记录的是分段策略下的动作概率，IS权重（`old/rollout`）可以在token级或序列级上重加权；但若是bypass模式，ratio的分母本身就是分段的，PPO clip只是把偏离限制在一个信赖域内，不能恢复成一个一致的策略比率。
2. **状态分布偏移**：动作分布校正不改变"哪些前缀被访问到"的分布；一条前缀由旧权重生成、后缀在新权重下采样，其状态分布既不是`d^{π_old}`也不是`d^{π_new}`。这类偏差需要trajectory级IS，方差通常不可接受，verl没有做。
3. **组内/批内baseline与KL reward的混合版本效应**：GRPO/RLOO的组内baseline通常在同一组内（同一prompt的多个session）计算，如果这些session的版本跨度不同，组均值就不再是单一策略下的期望；KL-in-reward在bypass模式下直接吃混合的`old_log_probs`，拼接点两侧参照不同。IS权重不会修正baseline，也不会修正KL reward的参照。

这也是为什么verl在实践中更依赖"准入 + 少量off-policy + PPO clip / TIS"这套组合，而不是试图给拼接轨迹算一个完美的校正。读代码时我会把它理解成一种"承认近似、把偏差控制在可定价范围内的工程选择"：准入控制样本年龄，`drop`/`wait`控制生产速度，TIS/RS控制单个token/序列的影响，`bypass`/`decoupled`决定要不要为anchor重算付一次前向。它不保证数学上无偏，但每一层防线的代价和触发条件都能在源码里定位。

## 六、权重同步的显存与带宽账

最后回到权重同步本身，因为恢复策略能不能成立，取决于同步阶段会不会把推理GPU挤爆。

异步后端里，`NCCLCheckpointEngine`为每个参与通信的rank分配两块`bucket_size`的buffer（[verl/checkpoint_engine/nccl_checkpoint_engine.py第165–173行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/nccl_checkpoint_engine.py#L165-L173)），在`num_senders == 1`时通过交换`send_buf`/`recv_buf`把"填充当前bucket"与"广播上一个bucket"流水化，而在`num_senders > 1`时退化为顺序等待以避免多源集合通信死锁（[第338–398行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/nccl_checkpoint_engine.py#L338-L398)）。源码注释明确写了设备内存开销是`2 * bucket_size`；当前配置默认`update_weights_bucket_megabytes: 2048`（[verl/trainer/config/rollout/rollout.yaml第275–296行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/rollout/rollout.yaml#L275-L296)，`CheckpointEngineConfig`同样默认`2048`，见[verl/workers/config/rollout.py第125–135行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/rollout.py#L125-L135)；注：`rollout.yaml`第291行注释仍写`512MB`，实际值以第296行与dataclass为准），所以NCCL路径每rank的buffer开销约4 GiB。这个数字要和`release_kv_cache`之后释放出来的KV空间一起看：如果64K轨迹的KV曾占10–20 GiB，同步前释放它既是为了避免新旧权重共存时的OOM，也是为了给bucket buffer腾地方。

`NCCLCheckpointEngine.send_weights()`里有一个值得注意的细节：未被纳入通信组的actor worker（`self.rank < 0`）虽然不参与NCCL通信，仍必须把weight generator走完（[第329–332行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/nccl_checkpoint_engine.py#L329-L332)），而`self.rank > 0`的actor worker会进入`_relay_weights()`参与多源中继（[第334–336行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/nccl_checkpoint_engine.py#L334-L336)），因为`per_tensor_generator`这类生成器在产出每个张量时本身包含Megatron/FSDP的集合通信；若跳过消费，生成器不推进，其它rank的集合通信就会卡住。这是"惰性生成器与通信组交错"时典型的死锁预防，也解释了为什么checkpoint engine的`update_weights`要同时发起`actor_wg.update_weights`与`rollout.update_weights`，而不是先让训练侧把所有权重打包好再发。

在`naive`（同进程共置）路径下，权重传输走CUDA IPC或共享内存的分桶sender，训练侧还要处理`expandable_segments`切换、actor offload和KV池恢复（见第3.5节）。这套路径没有NCCL双缓冲的4 GiB固定开销，但会短暂同时持有训练侧参数与推理侧权重，因此`engine_workers.update_weights()`在需要时把actor参数offload到CPU，并在传完后`resume(tags=["kv_cache"])`。两种路径在同步前后的HBM与Host内存变化对比如下：

<div align="center">
  <img src="./pics/memory-sync-accounting.svg" alt="verl权重同步阶段异步NCCL路径与同步naive路径的HBM与Host内存物理布局对比图" width="100%">
</div>

两种路径的共同点是：**权重的"同步点"与KV cache的"失效点"是同一个时刻**，无论走哪种后端，旧KV都不会被带到新权重下继续decode。

## 七、分析边界

全文结论来自`volcengine/verl`固定commit `10db40d0da4d59150bb389960b77585f81a89b8d`的源码阅读，未在GPU上执行训练或采集吞吐基准；文中KV显存、prefill FLOPs与token列表内存均按正文给出的模型规格与公式估算。

本文未覆盖三个方向：vLLM/SGLang引擎内部scheduler在abort后回收running batch的具体时序、多机多卡下的真实权重同步延迟与re-prefill吞吐，以及基线中尚未在默认路径启用的`CheckpointEngineWithCache`/`get_weights`抽象。后续值得单独深入的两条线是：`rollout_correction`的数值行为与`bypass`/`decoupled`的实验对照，以及V1 `separate_async`的hybrid切换收益模型。

## 参考

- [深入浅出理解verl源码（Rollout）](../multi-turn/code-walk-through/readme-2.md)：rollout的基础流程与AgentLoop入口。
- [HybridFlow veRL原文浅析](../readme.md)：HybridFlow论文的架构与数据流。
- [Kimi K1.5: Long Context RL的成功实践](../../partial-rollout/readme.md)：partial rollout的论文动机。
- [16个开源RL框架的异步训练基础设施横向调研](../../async-rl-training-landscape/readme.md)：跨框架的准入、权重回传与一致性对比。
- [verl Checkpoint Engine README](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/checkpoint_engine/README.md)：后端拓扑与benchmark表。
- [verl源码（fixed commit）](https://github.com/volcengine/verl/tree/10db40d0da4d59150bb389960b77585f81a89b8d)：本文所有源码引用的基线。

# 在线蒸馏的三条路线：verl MOPD、KDFlow与ms-swift DFT/Channel Loss

最近在比对几个"在线蒸馏"实现，遇到了一个容易混淆工程边界的问题：各框架里叫作"蒸馏"的实现，实际对应的并不是同一件事。verl的Multi-Teacher On-Policy Distillation（MOPD）里，教师是一个独立的推理服务器，学生生成完轨迹后，由教师服务器返回top-k logprobs，再在actor的损失里和PPO loss相加；KDFlow的on-policy KD里，教师侧只做prefill并传出hidden states，学生进程加载教师的`lm_head`，自己把hidden投影成logits再算全词表KL；而ms-swift的DFT/Channel Loss根本没有教师，它是在SFT的token级交叉熵上乘一个`exp(-CE)`权重，并按channel统计每类数据的损失。

"在线"这个词也被用得很宽。严格说，在线蒸馏指学生用当前策略采样轨迹、教师对这些on-policy轨迹打分；但ms-swift的DFT是离线SFT，KDFlow则同时有SFT、off-policy KD和on-policy KD三条路径。如果把这三个实现放在一张表里只比较"KL公式"，会漏掉最关键的工程差异：教师信号以什么形态跨进程传输、在哪个张量上被合并、学生轨迹由谁生成、多教师如何路由和隔离资源。这些问题决定了显存、延迟和训练稳定性，也决定了出了问题时该去哪一层排查。

此前[HybridFlow veRL 原文浅析](../verl/readme.md)讲了verl的整体架构，[16 个开源 RL 框架的异步训练基础设施横向调研](../async-rl-training-landscape/readme.md)横向比较了异步训练但没有展开蒸馏，rollout侧的abort/resume、版本准入与IS记账见[verl 异步 rollout 恢复、版本准入与权重同步](../verl/async-rollout-recovery/readme.md)。本文聚焦四个问题：

1. 教师信号从哪里来、以什么形态进入训练进程；
2. 它在哪一层与on-policy的RL损失合并，梯度怎么流；
3. 学生轨迹由谁生成，学生和教师分别承担哪部分前向；
4. 多教师如何按样本路由、如何分配GPU，以及top-k KL与token-level loss在数据流上的差异。

下文先建立一个四问框架，再按verl MOPD、KDFlow、ms-swift DFT/Channel Loss三条路线逐条走源码，最后用一张表把机制差异和工程取舍收拢。

## 一、概念：四个判定问题与三种教师信号

### 1.1 "在线"的判定：学生轨迹由谁生成

**在线蒸馏（on-policy distillation）的核心是：学生轨迹来自学生当前策略的rollout，教师只对这些轨迹做评估。** 这带来两个与离线蒸馏不同的性质：训练分布会随着学生更新而移动；教师信号只定义在学生实际生成出的轨迹前缀上，因此不需要预先准备"标准答案"式的监督数据。代价是每次更新前都要生成一批新轨迹，rollout和教师打分都会进入训练关键路径。

反过来，离线蒸馏（off-policy KD）从固定数据集取"prompt + response"，教师对学生或教师生成的数据打分；SFT更简单，只用标签计算交叉熵。三者最直接的区别不是loss公式，而是**数据分布是否随学生策略变化、以及教师是否需要在每次step重新前向**。后文比较三条路线时，我会先看它们的轨迹来源，再看教师信号。

### 1.2 三种教师信号形态

**第一种是采样token的logprob**。教师只对学生已经采样出的那个token给出`log p_teacher(a_t | s_t)`，训练端把它与学生的`log p_student(a_t | s_t)`相减，得到k1/k2/k3等单样本KL估计。它的通信量最小，每个响应位置只需要一个标量；但它只告诉学生"你采的这个token在教师眼里概率多少"，不告诉学生其他token的分布长什么样。

**第二种是top-k分布**。教师返回每个位置概率最高的k个token的ID和logprob（`teacher_ids`、`teacher_logprobs`），训练端在学生侧对这批ID取logits/log-softmax，按教师概率加权算forward KL。它比单个标量携带更多分布信息，又不必传输全词表logits；代价是top-k集合之外的概率质量被忽略，KL可能为负，需要clamp，同时学生侧仍需计算或流式投影出这批ID对应的logits/logprob。

**第三种是hidden states**。教师前向只输出最后一层hidden states，训练端用教师`lm_head`把hidden投影成完整词表logits，再与学生完整词表logits算KL。这种方式保留了完整词表分布，不需要教师暴露top-k接口，但要求训练端额外加载教师`lm_head`，并且学生与教师的tokenizer/vocab必须能对齐（否则要用跨tokenizer的DSKD等方案）。

拿一个具体尺寸算一笔账：设单条样本序列长`T=4096`、隐藏维`H=4096`、词表`V=152064`、top-k取`k=32`（`B=1`）。标量logprob以fp32传输只需`1 × 4096 × 4 B = 16.0 KiB`；top-k传输int32的`teacher_ids`加上bf16或fp32的`teacher_logprobs`，单样本通信量分别为`768 KiB`（48倍）或`1.00 MiB`（64倍），但如果学生侧eager路径直接物化`[1, 4096, 152064]`的logits，单样本峰值显存就会跳到`1.16 GiB`（bf16）或`2.32 GiB`（fp32）；hidden states以bf16传输`[4096, 4096]`需`32.0 MiB`（2048倍），以此换取学生侧通过教师`lm_head`还原全词表KL。这组张量变换与长上下文显存优化路径在3.5节末尾有完整对照图。

| 教师信号 | 传输内容 | 单样本通信量（T=4096, H=4096, k=32） | 训练端需要的额外计算 | 覆盖的分布 | 典型实现 |
| --- | --- | --- | --- | --- | --- |
| 采样token logprob | 每位置1个标量 | 16.0 KiB（1×） | 学生logprob | 单点 | verl的`k1/k2/k3` estimator模式 |
| top-k logprobs + ids | 每位置k个ID与标量 | 768 KiB（bf16）/ 1.00 MiB（fp32） | 学生logits在top-k上的取值或流式投影 | 高概率区域 | verl的`forward_kl_topk` |
| hidden states | 每位置hidden向量 | 32.0 MiB（bf16，2048×） | 教师`lm_head` + 学生logits（可分块） | 全词表 | KDFlow的`vanilla_kd` / DSKD |

### 1.3 合并层：advantage、loss还是token weight

即使教师信号相同，接入训练的位置也可以完全不同：

- **在advantage层合并**：把教师信号变成一个奖励或advantage分量，再走标准PPO。KDFlow没有RL阶段的advantage，它把KD直接当监督损失；而部分其他实现会把`teacher_logprob - student_logprob`作为advantage送进PPO，这就是"蒸馏即优势"。
- **在loss层合并**：保留任务RL的PPO loss，再额外加一个`coef × distill_loss`；或者把蒸馏损失转成advantage后走一次policy loss，再与任务policy loss相加。verl MOPD同时支持这两条路：`use_task_rewards`决定要不要任务PPO loss，`use_policy_gradient`决定蒸馏项是直接反传还是转成policy gradient。
- **在token weight层合并**：不引入教师，直接对每个token的交叉熵乘一个权重；ms-swift的DFT就是这种形式，`loss = CE × exp(-CE.detach())`。

一个常见的误区是把"直接反传KL"和"用KL当reward做policy gradient"当成同一件事。对于k1这种单样本估计，`k1 = log q_θ(a) - log p(a)`（[verl/trainer/ppo/core_algos.py 第 2228–2229 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/core_algos.py#L2228-L2229)）在`a ~ q_θ`下的期望才是`KL(q_θ || p)`，而对`θ`直接求导只得到`+∇_θ log q_θ(a)`，其期望`E_{a~q}[∇_θ log q_θ(a)] = 0`且与教师分布`p`完全无关；verl因此在配置校验里明确禁止`loss_mode=k1`与`use_policy_gradient=false`组合（[verl/workers/config/distillation.py 第 120–124 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/distillation.py#L120-L124)），并在`forward_kl_topk`开启policy gradient时打印警告，提示此时更新仅使用采样token的logprob梯度而忽略其余top-k分布信号（[第 112–118 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/distillation.py#L112-L118)）。

### 1.4 多教师：路由与资源

多教师要回答两个问题：**按什么路由**，以及**教师放在哪**。路由通常用一个样本字段（数据源、任务名、teacher key）把样本分给对应教师；资源上则有两种典型做法，一是每个教师起独立推理服务器、训练端按key找负载均衡器，二是每组教师对应一组Ray worker，按样本切片后分别前向、再把结果拼回去。前者更像在线服务，扩展和隔离更自然；后者更像训练sidecar，和训练进程的GPU拓扑绑定更紧。verl和KDFlow恰好各走了其中一条。

### 1.5 "蒸馏"的词义边界

把ms-swift的DFT/Channel Loss纳入对照，是因为它们在很多讨论里与蒸馏并列出现，但机制上没有任何教师信号：DFT只依赖模型自己对标签的交叉熵，Channel Loss只按channel分组统计损失，二者都不引入新的教师分布。**如果要在ms-swift里找带教师的蒸馏，那是GKD（`rlhf_type='gkd'`）那条路径，不是DFT**；下文分析聚焦DFT与Channel Loss的源码机制。

## 二、三个实现的全貌

### 2.1 verl MOPD：把教师变成一组可路由的推理服务器

verl的OPD在trainer侧做，当前默认的V1 `PPOTrainer`与legacy `RayPPOTrainer`都把这个loss接进actor（例如[ray_trainer.py 第 1339–1360 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/ppo/ray_trainer.py#L1339-L1360)），入口配置是`distillation`（[verl/trainer/config/distillation/distillation.yaml](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/distillation/distillation.yaml#L1-L113)，由[ppo_trainer.yaml 第 42–43 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/ppo_trainer.yaml#L42-L43)默认挂载）。`distillation.enabled=true`时，训练初始化会创建`MultiTeacherModelManager`，为每个教师起一套`RolloutReplica`（vLLM/SGLang/TRT-LLM都复用），每个教师有自己的`GlobalRequestLoadBalancer`和`LLMServerClient`。学生轨迹仍由学生自己的rollout生成；在AgentLoop的后处理阶段，按样本的`teacher_key`（默认`data_source`）查到对应教师，用`max_tokens=1` + `prompt_logprobs`做一次前向，拿回top-k或采样点logprob。

损失侧，`distillation_ppo_loss`同时承担两个角色：它被传给actor engine当`loss_fn`，在logits processor阶段计算top-k蒸馏损失，在最终loss阶段把蒸馏损失与普通PPO loss合并；`use_policy_gradient=true`时，蒸馏损失被取负后当advantage，再走一遍`policy_loss`。多教师路由发生在逐样本的AgentLoop后处理，而不是trainer的batch切分。

### 2.2 KDFlow：教师只出hidden，学生侧算全词表KL

KDFlow有三个入口：`train_sft`、`train_kd_off_policy`、`train_kd_on_policy`（`kdflow/cli/`）。on-policy路径先用SGLang rollout生成学生回答，再把"学生prompt + 回答"交给教师SGLang engine做一次`max_new_tokens=0`的prefill，只取hidden states；学生训练进程预先只加载教师的`lm_head`，收到hidden后投影成teacher logits，再与学生自己的logits算KL、JSD、TVD等损失。训练后端只有FSDP2，rollout与teacher都是SGLang服务，学生权重在每步后通过Gloo gather + CUDA IPC同步回rollout，自蒸馏场景下还会用EMA权重更新教师。

KDFlow的on-policy训练循环里没有PPO/advantage/IS；它把"学生生成、教师prefill、学生loss、权重同步"当成一个监督式蒸馏循环来跑，并强制`kd_ratio == 1.0`（on-policy路径不做CE混合）。离线路径复用同一套student/teacher actor，只是数据来自`SFTDataset`；SFT路径不加载教师。

### 2.3 ms-swift DFT/Channel Loss：没有教师的token加权

ms-swift的DFT（Dynamic Fine-Tuning）是SFT训练里的一个损失重加权开关：`enable_dft_loss=true`时，`per_token_loss_func`对标准交叉熵`loss`计算`exp(-loss)`（在`torch.no_grad()`下），再乘回loss。Channel Loss（`enable_channel_loss=true`）则是把每个样本的`channel`字段带到batch，按channel统计loss并跨卡聚合；它只影响日志指标，不影响梯度；若要让channel影响梯度，要用独立的`loss_scale`机制（每个样本可带一个`loss_scale`，训练端按token乘到loss上）。

ms-swift另提供带教师的GKD路径（`rlhf_type='gkd'`，配置见`swift/arguments/rlhf_args.py`中的`teacher_model`、`teacher_model_server`、`gkd_logits_topk`），与DFT/Channel Loss相互独立；本节及第五节分析聚焦DFT与Channel Loss。

### 2.4 三条路线对照

三条路线的数据流可以用下面这张图概括，箭头顺序对应一次训练step里轨迹、教师信号与梯度的流动路径：

<div align="center">
  <img src="./pics/distillation-dataflow-comparison.svg" alt="verl MOPD、KDFlow与ms-swift DFT/Channel Loss三条路线数据流对照" width="100%">
</div>

图里最显眼的区别是"教师信号在哪里被消费"：路线A在AgentLoop后处理阶段消费教师的top-k标量与ID，路线B在教师prefill后消费hidden states并在学生侧投影还原词表logits，路线C没有任何教师信号；而路线A在`distillation_ppo_loss`里还要再与任务PPO损失合并，路线B和路线C都直接落在学生侧的监督损失上。

| 维度 | verl MOPD | KDFlow | ms-swift DFT/Channel Loss |
| --- | --- | --- | --- |
| 学生轨迹 | 学生rollout生成（on-policy） | on-policy由SGLang rollout生成；off-policy/SFT用数据集 | 数据集（SFT，离线） |
| 教师信号 | top-k logprobs（或采样token logprob） | teacher hidden states | 无教师 |
| 教师计算在哪 | 独立教师推理服务器 | 独立教师SGLang engine，只prefill | 无 |
| 学生侧额外模块 | 无，直接用actor logits | 教师`lm_head` | 无 |
| 合并层 | `distillation_ppo_loss`：与PPO loss相加，或转policy gradient | 学生侧KD loss直接反传；可混CE | token级CE乘`exp(-CE)`；Channel Loss仅监控 |
| 多教师 | `teacher_key`路由 + 每教师资源池/负载均衡 | `teacher_routing_key`分组 + 逐组wake/forward/sleep | 不适用 |
| 是否有RL/advantage/IS | 有（复用PPO训练器） | 无（监督式KD） | 无（SFT） |
| 代表实现位置 | `verl/trainer/distillation/` + `experimental/teacher_loop/` | `kdflow/algorithms/vanilla_kd.py` | `swift/trainers/utils.py` |

## 三、verl MOPD的源码路径

### 3.1 配置归一化：把`teacher_models`变成按key的路由表

`distillation`的配置由`DistillationConfig`归一化（`verl/workers/config/distillation.py`第221–320行）。`teacher_models`在YAML里是一个dict，默认只有一个`teacher_model`条目；`_resolve_teacher_models()`会在单教师时把这个条目补全为"占满整个教师资源池、key为`default`"，在多教师时把默认的`teacher_model`弹掉、要求用户给每个教师显式命名，最后按`teacher_config.key`重建dict。这样做是为了让YAML的条目名和路由key解耦，但副作用正如源码注释所警告的：如果用户把第一个教师仍叫`teacher_model`、第二个叫`teacher_model2`，默认项会被`pop`掉，只剩下第二个教师生效（[distillation.yaml 第 67–81 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/distillation/distillation.yaml#L67-L81)）。

每个教师还有三条约束在配置阶段检查：`model_path`、`key`、`num_replicas`必须配置；`prompt_length + response_length + 1`不能超过教师`max_model_len`；若`loss_mode`需要top-k，vLLM的`max_logprobs`必须不小于`topk`（否则在`_validate_topk_logprobs`里直接报错或自动补上）。`validate_and_prepare_for_distillation()`还会把教师的`inference.prompt_length`改写成"学生prompt + 学生response"，把`response_length`改成1，因为教师需要对整条学生序列做一次前向，返回每个位置的`prompt_logprobs`，`response_length=1`只是推理接口所需的最小生成token数（[verl/workers/config/distillation.py 第 172–219 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/distillation.py#L172-L219)）。

### 3.2 教师资源池与每教师负载均衡器

`MultiTeacherModelManager`是编排入口（[verl/experimental/teacher_loop/teacher_model.py 第 164–214 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L164-L214)）。它把`distillation.n_gpus_per_node * nnodes`这个教师资源池按每个教师的`world_size = num_replicas * per_replica_world_size`切成子池，再为每个key创建一个`TeacherModelManager`：

```python
def _initialize_teacher_model_managers(self):
    teacher_models = self.distillation_config.teacher_models
    split_sizes = [teacher.world_size for teacher in teacher_models.values()]
    split_pools = split_resource_pool(self.resource_pool, split_size=split_sizes)

    for (key, teacher_model_config), teacher_pool in zip(teacher_models.items(), split_pools, strict=True):
        manager = TeacherModelManager(
            distillation_config=self.distillation_config,
            teacher_model_config=teacher_model_config,
            resource_pool=teacher_pool,
        )
        self.teacher_model_managers[key] = manager
        self.server_addresses[key] = manager.server_addresses
        self.server_handles[key] = manager.server_handles
        self.load_balancer_handle[key] = manager.load_balancer_handle
```

这段代码（[teacher_model.py 第 190–204 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L190-L204)）把"资源分配"和"服务创建"绑在一起：`split_resource_pool`只按bundle序号线性切，不感知节点边界，因此`TeacherModelManager._validate_replica_node_alignment()`还要再检查每个replica是否跨了超过预期的节点（[第 112–153 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L112-L153)）。若一个教师的per-replica world size不能整除节点布局，它会直接fail-fast并提示调整`num_replicas`或并行度；这是一个务实的简化，把NP-hard的bin packing留给了用户，而不是在启动时自动重排拓扑。

每个`TeacherModelManager`用`get_rollout_replica_class(teacher.inference.name)`创建`RolloutReplica`，并把`name_suffix`设为路由key把`/`替换成`_`后的字符串（[第 88–99 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L88-L99)），避免多个教师的Ray actor重名。随后它为每个教师单独创建`GlobalRequestLoadBalancer`（[第 155–161 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L155-L161)），因此不同教师之间的请求不会混在同一个负载均衡器里；`MultiTeacherModelManager.get_client()`最终返回`{key: LLMServerClient}`的dict（[第 206–214 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_model.py#L206-L214)）。

### 3.3 逐样本路由：AgentLoop后处理里查教师

多教师真正发生路由的地方在`AgentLoopWorker._compute_teacher_logprobs()`（[verl/experimental/agent_loop/agent_loop.py 第 1001–1024 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/agent_loop/agent_loop.py#L1001-L1024)）。学生轨迹（prompt + response）生成完后，后处理会从这里取`sample_kwargs`里`distillation.teacher_key`对应的字段，归一化成Python值作为`routing_key`，再交给`AsyncTeacherLLMServerManager.compute_teacher_logprobs_single()`：

```python
if self.distillation_enabled and not validate:
    routing_key = None
    if sample_kwargs is not None:
        routing_value = sample_kwargs.get(self.teacher_key)
        if routing_value is not None:
            routing_key = routing_value.item() if hasattr(routing_value, "item") else routing_value
    teacher_ids, teacher_logprobs = await self.teacher_server_manager.compute_teacher_logprobs_single(
        sequence_ids=prompt_ids + response_ids,
        multi_modal_data=output.multi_modal_data,
        mm_processor_kwargs=output.mm_processor_kwargs,
        routing_key=routing_key,
    )
    output.extra_fields["teacher_ids"] = teacher_ids
    output.extra_fields["teacher_logprobs"] = teacher_logprobs
```

路由决策在`AsyncTeacherLLMServerManager._resolve_teacher_key()`（[verl/experimental/teacher_loop/teacher_manager.py 第 100–114 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_manager.py#L100-L114)）：单教师时无条件返回唯一key，忽略样本字段；多教师时`routing_key`缺失或不在配置里都会抛`ValueError`。教师查询的采样参数由`_get_teacher_sampling_params()`固定为`max_tokens=1`、`temperature=1.0`、`prompt_logprobs=topk`（top-k模式）或0（estimator模式），并注释说明`temperature`对`prompt_logprobs`没有影响（[第 35–57 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_manager.py#L35-L57)）。教师返回的是`prompt_ids`与`prompt_logprobs`，请求端把它们转成tensor后断言长度与`sequence_ids`相同（[第 116–142 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/experimental/teacher_loop/teacher_manager.py#L116-L142)）。

值得强调的是，**教师前向是在学生生成完成之后、由AgentLoop的后处理发起的**，不是和decode同步进行的。对学生轨迹的每个token，教师的条件上下文正是学生实际生成出的前缀，这正是on-policy的含义；但这也意味着每个样本都会多一次教师RPC，教师负载高或某个teacher key的样本占比高时，训练端会被这个查询的尾部延迟拖住。

### 3.4 损失合并：`distillation_ppo_loss`的双重身份

训练侧把actor的`loss_fn`从`ppo_loss`换成`distillation_ppo_loss`（[verl/workers/engine_workers.py 第 637–645 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine_workers.py#L637-L645)）。这个函数有两个入口（[verl/trainer/distillation/losses.py 第 165–227 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L165-L227)）：`student_logits is not None`时，它是logits processor，计算top-k蒸馏损失；否则它是最终损失，把蒸馏损失与PPO loss合并。

```python
# Called as final policy loss
distillation_loss_config = distillation_config.distillation_loss
distill_loss, distill_metrics = distillation_loss(config, distillation_config, model_output, data)
if not distillation_loss_config.use_task_rewards and not distillation_loss_config.use_policy_gradient:
    policy_loss = 0.0
    policy_metrics = {}
else:
    policy_loss, policy_metrics = ppo_loss(config, model_output, data, dp_group)
    if not distillation_loss_config.use_task_rewards:
        policy_loss = 0.0

policy_metrics.update(distill_metrics)
distillation_loss_coef = (
    distillation_loss_config.distillation_loss_coef if distillation_loss_config.use_task_rewards else 1.0
)
policy_loss += distill_loss * distillation_loss_coef
```

这段（[losses.py 第 207–227 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L207-L227)）把合并策略写得很直白：`use_task_rewards=true`时保留PPO任务损失，并按`distillation_loss_coef`加蒸馏项；`use_task_rewards=false`时把任务PPO损失置零，只留蒸馏项（系数强制为1）。`use_policy_gradient`的选择发生在更里层的`distillation_loss()`（[第 268–290 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L268-L290)）：为真时调用`policy_loss_fn`，把`advantages = -distillation_losses.detach()`传进去；为假时直接对蒸馏损失做`agg_loss`反传。前者的含义是"把每token的负KL当成奖励，走PPO的ratio/clip"；后者是"把KL当可微监督目标直接反传"。

`distillation_loss()`还支持`loss_max_clamp`和`log_prob_min_clamp`两个数值保护：前者把蒸馏损失夹在`[-max, max]`（k1可以为负），后者把教师/学生logprob下限夹住，避免`log q - log p`在极端概率处数值爆炸（[第 252–260 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L252-L260)）。这些clamp和`AggregationType`一起影响最终损失；读配置时不要只看`loss_mode`。

### 3.5 top-k KL：从`forward_kl_topk`、分块路径到VeOmni融合kernel

当`loss_mode=forward_kl_topk`时，教师返回的是top-k的`teacher_ids`与`teacher_logprobs`。学生侧的策略分派在`compute_topk_loss()`完成（[verl/trainer/distillation/losses.py 第 123–162 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L123-L162)，`match config.strategy`在第137–148行），FSDP与VeOmni的非融合路径共用[verl/trainer/distillation/fsdp/losses.py 第 75–149 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/fsdp/losses.py#L75-L149)的`compute_forward_kl_topk()`：

```python
student_log_probs = F.log_softmax(student_logits, dim=-1)
student_topk_ids = torch.topk(student_log_probs, k=teacher_topk_ids.shape[-1], dim=-1).indices
student_topk_log_probs = torch.gather(student_log_probs, dim=-1, index=teacher_topk_ids)
student_mass = student_topk_log_probs.exp().sum(dim=-1)
teacher_mass = teacher_topk_log_probs.exp().sum(dim=-1)
...
distillation_losses = kl_divergence(log_q=student_topk_log_probs, log_p=teacher_topk_log_probs)
```

这段节选自[fsdp/losses.py 第 122–130 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/fsdp/losses.py#L122-L130)（省略了clamp与诊断指标）。它算的是`KL(P_teacher_topk || Q_student_on_topk)`：教师top-k分布作为`P`，学生只在这批top-k ID上取logprob作为`Q`。由于top-k之外的概率质量被截断，`P`与`Q`都不归一，KL可能为负，`compute_forward_kl_topk()`最后会把`distillation_losses.clamp_min(0.0)`（[losses.py 第 364–365 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L364-L365)）。同一段代码还会算`student_mass`、`teacher_mass`，以及teacher/student top-k的重叠率与重叠token的KL贡献，作为诊断指标（[fsdp/losses.py 第 132–141 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/fsdp/losses.py#L132-L141)；[losses.py 第 333–362 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/losses.py#L333-L362)）。

长上下文下，上述eager路径的显存瓶颈在于`F.log_softmax(student_logits, dim=-1)`产生的`[B, T, V]`中间缓冲以及`student_logits`本身的物化。verl围绕这个问题提供了两条独立路径：

第一条是**verl FSDP侧的分块路径（`use_chunked_topk`）**。配置项`use_chunked_topk`默认关闭（[DistillationLossConfig 第 72–82 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/distillation.py#L72-L82)），开启后[fsdp/losses.py 第 112–120 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/fsdp/losses.py#L112-L120)改走`_chunked_topk_log_probs()`，按`chunked_topk_chunk_size`（默认4096）沿token维流式计算`logsumexp`与`gather`，避免额外物化`[B, T, V]`的`log_softmax`缓冲。它仍接收上游传入的`student_logits`，适合超长上下文（例如`>=64K`）以时间换显存。

第二条是**VeOmni的融合线性投影路径（`chunk_topk_distill_function`）**。[verl/workers/engine/veomni/transformer_impl.py 第 856–879 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine/veomni/transformer_impl.py#L856-L879)把`teacher_topk_ids`和`teacher_topk_log_probs`放入`model_inputs`，由模型的`ForCausalLMLoss`路由给VeOmni的`chunk_topk_distill_function`，在chunk内直接流式完成`hidden @ lm_head.weight`、logsumexp与top-k gather，连`[B, T, V]`的`student_logits`本身都不物化：

```python
# Pass teacher top-K tensors so ForCausalLMLoss routes to
# chunk_topk_distill_function for fused distillation. ...
distillation_use_topk = tu.get_non_tensor_data(data=micro_batch, key="distillation_use_topk", default=False)
if distillation_use_topk and "teacher_ids" in micro_batch.keys():
    ...
    teacher_topk_ids = micro_batch["teacher_ids"].values().unsqueeze(0)
    teacher_topk_log_probs = micro_batch["teacher_logprobs"].values().unsqueeze(0)
    ...
    model_inputs["teacher_topk_ids"] = teacher_topk_ids
    model_inputs["teacher_topk_log_probs"] = teacher_topk_log_probs
```

这段节选自[verl/workers/engine/veomni/transformer_impl.py 第 856–879 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine/veomni/transformer_impl.py#L856-L879)。VeOmni侧的`chunk_topk_distill_function()`接收`hidden_states`、`weights`、`labels`、`teacher_topk_ids`、`teacher_topk_log_probs`等参数，返回`(log_probs, entropy, distillation_losses, student_mass, teacher_mass)`，其中`student_mass`/`teacher_mass`被detach（[veomni/ops/kernels/cross_entropy/chunk_topk_distill.py 第 329–375 行](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/cross_entropy/chunk_topk_distill.py#L329-L375)）；[verl/workers/engine/fsdp/transformer_impl.py 第 1365–1376 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine/fsdp/transformer_impl.py#L1365-L1376)再从`output.fused_linear_aux`读出`distillation_losses`等字段，转成nested tensor交给后续的`compute_forward_kl_topk()`。这条融合路径同时降低了教师侧输出传输和学生侧logits物化的显存开销，代价是依赖VeOmni的融合算子实现。

Megatron的情况更复杂：它沿vocab维做TP，教师top-k ID是全局ID，而每个rank只有`[vocab_start, vocab_end)`的logits。[verl/trainer/distillation/megatron/losses.py](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/megatron/losses.py#L58-L260)里有一个自定义`_VocabParallelKLDivergence` autograd Function（第58–260行），前向先`all_reduce(MAX)`求全局logits max、`all_reduce(SUM)`求sum-exp，再判断哪些top-k ID落在本地shard，局部求和后再all-reduce KL与top-k质量；反向按闭式梯度`dL/dz_j = m_A * p_j - q_j * 1[j in A]`实现（[第 242 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/megatron/losses.py#L242)、[第 247 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/distillation/megatron/losses.py#L247)），其中`A`是落在当前shard且未被`log_prob_min_clamp`截断的教师top-k集合，`m_A = sum_{i in A} q_i`是跨TP rank归约后的有效教师top-k概率质量（因top-k截断与clamp，通常`m_A <= 1`，不能省去这个缩放因子）。这类实现只在TP>1的Megatron路径使用，读源码时要与FSDP的dense top-k路径分开看。

把1.2节的字节账、本节的eager/分块/VeOmni融合/Megatron TP四条top-k实现，以及下一节KDFlow的hidden states路径汇总到一张张量变换图里，各路线的通信与显存落点会非常清楚：

<div align="center">
  <img src="./pics/topk-vs-hidden-tensor-shapes.svg" alt="标量logprob、top-k eager/分块/VeOmni融合/Megatron TP与hidden states的张量shape与通信显存变换" width="100%">
</div>

### 3.6 一个容易误读的点：默认配置与dataclass默认值

`distillation.yaml`里`loss_mode: k3`、`topk: 32`、`use_policy_gradient: false`、`loss_max_clamp: null`、`log_prob_min_clamp: null`（[第 23–43 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/trainer/config/distillation/distillation.yaml#L23-L43)）；`DistillationLossConfig`的dataclass默认值则是`loss_mode: "k3"`、`topk: 128`、`use_policy_gradient: True`、`loss_max_clamp: 10.0`、`log_prob_min_clamp: -10.0`（[verl/workers/config/distillation.py 第 65–88 行](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/config/distillation.py#L65-L88)）。最终生效的是Hydra合并后的YAML，因此如果只读dataclass会得到错误的默认行为判断：例如在默认YAML下，k3是直接反传的监督损失，而不是policy gradient，排查默认执行分支时应以YAML合并后的配置为准。

## 四、KDFlow：hidden states路线

### 4.1 三条训练路径共用一套actor

KDFlow的入口在`kdflow/cli/`：`train_sft.py`本地初始化学生与SFT trainer；`train_kd_off_policy.py`创建teacher group、student group与`OffPolicyKDTrainer`；`train_kd_on_policy.py`在此基础上多创建`RolloutActorGroup`，使用`PromptDataset`和`OnPolicyKDTrainer`。三条路径共享`FSDP2Strategy`（唯一训练后端）、`DistillModel`、`ALGO_DICT`与`LOSS_DICT`（`kdflow/backend/__init__.py`第4行；`kdflow/algorithms/__init__.py`第5行；`kdflow/loss/__init__.py`第6行）。

### 4.2 on-policy循环：学生生成、教师prefill、学生更新

`OnPolicyKDTrainer.fit()`是整条路径的骨架（[kdflow/trainer/on_policy_kd_trainer.py 第 148–251 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/trainer/on_policy_kd_trainer.py#L148-L251)）：每个rollout step先`self.rollout(prompt_batch, ...)`用SGLang router生成学生回答；然后`teacher.wakeup()`、`teacher.forward(rollout_samples)`让教师对学生prompt+回答做prefill并返回hidden states、`teacher.sleep()`；接着把样本切成global batch，交`student.async_run_distill(global_batch)`，由学生actor计算蒸馏损失、反传、优化；最后`student.update_rollout_weights()`把新权重同步回rollout（自蒸馏时再按频率`update_teacher_weights()`）。

学生轨迹由谁生成在这里非常明确：**学生轨迹由`RolloutActorGroup.generate()`通过SGLang router生成**（[kdflow/ray/rollout/rollout_group.py 第 233–261 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/rollout/rollout_group.py#L233-L261)），教师只对生成结果做prefill，不参与采样。on-policy路径还强制`kd_ratio == 1.0`（[on_policy_kd_trainer.py 第 86 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/trainer/on_policy_kd_trainer.py#L86)），因此不会混入原始标签的CE；这与off-policy路径可以混CE形成对照。

把主循环里与教师相关的几行摘出来，可以看到rollout、teacher与student三个阶段的先后顺序（节选自[kdflow/trainer/on_policy_kd_trainer.py 第 171–210 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/trainer/on_policy_kd_trainer.py#L171-L210)）：

```python
rollout_samples = self.rollout(prompt_batch, **self.generate_kwargs)

teacher_start = time.time()
if self.args.train.enable_sleep:
    self.teacher.wakeup()
rollout_samples_for_kd = self.teacher.forward(rollout_samples)
if self.args.train.enable_sleep:
    self.teacher.sleep()

...
for global_batch in all_global_batches:
    status_list = ray.get(self.student.async_run_distill(global_batch))
```

`rollout`阶段返回的是已经按学生prompt + response拼好的micro-batch列表；`teacher.forward`只做一次prefill，把`teacher_hiddens`放进每个micro-batch；随后`student.async_run_distill`才在这些batch上算损失并反传。注意单教师模式下，外层trainer在`teacher.forward`前后执行`wakeup`/`sleep`；多教师模式下，`MultiTeacherActorGroup.wakeup()`和`.sleep()`本身是`pass`空操作（[multi_teacher_group.py 第 90–96 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/multi_teacher_group.py#L90-L96)），真正的按key切换显存只在`MultiTeacherActorGroup.forward()`内部对每个教师组执行一次，因此"教师什么时候在GPU上"完全由教师阶段的生命周期控制，学生训练阶段不会与教师共享显存（除非关闭sleep）。

`OnPolicyKDTrainer.rollout()`里的`_build_rollout_sample()`（[第 411–480 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/trainer/on_policy_kd_trainer.py#L411-L480)）把同一条response分别用学生和教师的chat template重新tokenize：学生侧得到`stu_input_ids`/`stu_attn_mask`/`stu_loss_mask`，教师侧得到`tea_*`；若两侧tokenizer相同且`tea_prompt == stu_prompt`，则直接clone学生tokenization，避免重复编码。`tea_full_texts`是给教师SGLang engine的原始文本，`loss_masks`用于从教师hidden states中筛出response位置。这里没有`rollout_log_probs`的参与（样本里该字段为`None`，第465行），因为KDFlow不做PPO/IS，只在学生侧对response token算KD损失。

### 4.3 教师hidden states与学生的`lm_head`

教师侧`TeacherRayActor.forward()`（[kdflow/ray/train/teacher_actor.py 第 94–139 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/teacher_actor.py#L94-L139)）把`tea_full_texts`和去掉padding的`tea_loss_mask`交给`SGLangEngineService.generate()`，采样参数是`{"max_new_tokens": 0}`，返回`return_hidden_states=True`的hidden states；然后按样本拼成numpy数组，通过Ray object传给trainer。`SGLangEngineService._handle_generate()`在engine子进程里调用`engine.generate(...)`，从`output["meta_info"]["hidden_states"][0]`取hidden、按`loss_mask`过滤、转成共享内存tensor放进`hidden_queue`（[kdflow/backend/sglang/sglang_engine.py 第 137–180 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/backend/sglang/sglang_engine.py#L137-L180)）；`generate()`在调用方从队列逐样本取回（[第 261–323 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/backend/sglang/sglang_engine.py#L261-L323)）。这条路径的通信量是`[response_tokens, hidden_size]`，比全词表logits小，但比top-k logprobs大。

教师actor发请求的这段代码把"只prefill、不生成"写得很清楚（节选自[kdflow/ray/train/teacher_actor.py 第 120–136 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/teacher_actor.py#L120-L136)）：

```python
hidden_states_list = self.engine_service.generate(
    prompt=prompts,
    loss_masks=unpadded_loss_masks,
    sampling_params={"max_new_tokens": 0},
    return_hidden_states=True,
    image_data=image_data,
)
...
batches[mb_idx]["teacher_hiddens"] = ray.put(mb_hidden_np)
```

`sampling_params={"max_new_tokens": 0}`让SGLang只走prefill，不进入decode；`loss_masks`预先在Python侧按`tea_attn_mask`去掉padding，engine子进程据此只回传response位置的hidden。`ray.put(mb_hidden_np)`把hidden放回对象存储，随后由trainer在切global batch时一并交给学生actor；hidden在Ray object store里是以numpy数组形式存在的，不会在教师侧转成logits。

学生侧在初始化时只加载教师`lm_head`（或tied embedding）：`StudentRayActor.load_only_lm_head()`从教师checkpoint读取`lm_head.weight`或`model.embed_tokens.weight`（[kdflow/ray/train/student_actor.py 第 192–230 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_actor.py#L192-L230)），多教师时按`multi_teacher_config`的key维护一个`teacher_lm_head` dict（[第 133–139 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_actor.py#L133-L139)）。学生`DistillModel.forward()`只返回最后一层hidden states，不返回logits（[kdflow/models/model.py 第 89 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/models/model.py#L89)），因此`VanillaKD.training_step()`需要自己用`self.student.model.lm_head(student_hiddens)`得到学生logits，再用`teacher_lm_head(teacher_hiddens)`得到教师logits（[kdflow/algorithms/vanilla_kd.py 第 81–122 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L81-L122)）。这就是"教师只出hidden、logits在学生侧算"的完整链路。

学生侧算logits与KD loss的核心路径如下（节选自[kdflow/algorithms/vanilla_kd.py 第 119–136 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L119-L136)）：

```python
teacher_hiddens = teacher_hiddens.to(self.teacher_lm_head.weight)
teacher_logits = self.teacher_lm_head(teacher_hiddens)

student_logits = self.student.model.lm_head(student_hiddens)
minV = min(teacher_logits.shape[-1], student_logits.shape[-1])
teacher_logits = teacher_logits[:, :minV]
student_logits = student_logits[:, :minV]
...
kd_loss = self.loss_fn(student_logits, teacher_logits, reduction="none")
kd_loss = kd_loss.sum() / avg_token_num
```

这段代码印证了两个约束：`teacher_hiddens`必须先移到教师`lm_head`所在设备（学生侧只加载了权重，没有教师模型主体），并且教师/学生logits都按`minV`截断；因此KDFlow默认路径要求两侧词表至少前缀一致，跨tokenizer场景才需要DSKD/simple_ctkd的映射逻辑。`kd_loss.sum() / avg_token_num`里的`avg_token_num`是global batch内每个micro-batch的平均有效token数，不是单个micro-batch的token数，这样不同micro-batch的归约口径才一致。

### 4.4 学生侧损失：全词表KL、分块计算与`kd_ratio`

`VanillaKD.training_step()`（[vanilla_kd.py 第 67–151 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L67-L151)）同时支持分块与非分块两条计算分支：当配置了`args.train.chunked_loss_size`时，[第 91–112 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L91-L112)会调用`chunked_loss()`（`kdflow/loss/chunked_loss.py`）分块投影并归约KD loss，避免在学生侧物化完整的`[N_resp, V]` logits；未配置分块时则走上述eager分支，按最小vocab截断`minV = min(teacher_logits.shape[-1], student_logits.shape[-1])`，再调用`self.loss_fn(student_logits, teacher_logits, reduction="none")`。默认`kd_loss_fn="kl"`对应的`compute_kl_div()`是forward KL：`F.kl_div(log_softmax(student), softmax(teacher), reduction='none').sum(-1)`（[kdflow/loss/kl_div.py 第 7–21 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/loss/kl_div.py#L7-L21)，支持temperature）。若`kd_ratio < 1`，再算学生标签的CE，并按`(1 - kd_ratio) * ce_loss + kd_ratio * kd_loss`混合（[vanilla_kd.py 第 138–149 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L138-L149)）。on-policy路径强制`kd_ratio == 1.0`，所以只剩KD项。

多教师时，`compute_multi_teacher_logits()`按`teacher_routing_key`把`teacher_hiddens`分组，每组用对应key的`teacher_lm_head`算logits，再按原样本顺序拼回（[vanilla_kd.py 第 19–47 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/algorithms/vanilla_kd.py#L19-L47)）；它用`torch.cuda.Stream()`让不同教师的`lm_head`投影并行，最后`wait_stream`收拢。`MultiTeacherActorGroup.forward()`则是按key把样本切片、逐组`wakeup → forward → sleep`、再按原`(mbid, i)`拼回`teacher_hiddens`（[kdflow/ray/train/multi_teacher_group.py 第 56–88 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/multi_teacher_group.py#L56-L88)）。多教师目前只允许`vanilla_kd`（[kdflow/arguments/__init__.py 第 109–113 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/arguments/__init__.py#L109-L113)），DSKD/simple_ctkd没有多教师实现；`teacher_routing_key`必须在`teacher_processors`和`multi_teacher_config`里存在，否则数据集或actor初始化阶段会报错。

一个工程上的代价是：KDFlow的教师组是**顺序**wake/forward/sleep的，不同教师不会同时驻留显存；这降低了显存峰值，但多教师吞吐受最慢教师限制。另一个边界在`StudentActorGroup.async_run_distill()`的切分方式：`chunk_size = total_length // effective_actors`（[kdflow/ray/train/student_group.py 第 135–161 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_group.py#L135-L161)），当global batch长度不能整除actor数时，末尾余数样本不会落入任何actor的切片范围。

### 4.5 权重同步与自蒸馏

KDFlow的权重同步在`FSDP2Strategy.update_rollout_weights_from_tensor()`（[kdflow/backend/fsdp/fsdp_strategy.py 第 514–578 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/backend/fsdp/fsdp_strategy.py#L514-L578)）：遍历`state_dict`，按`2 GiB`的默认bucket聚合；每个rank把本地DTensor重分布为replicated并转成CUDA tensor，序列化后通过Gloo `gather_object`汇聚到`gather_src`，再由`gather_src`调SGLang的`update_weights_from_tensor`，最后`flush_cache`。自蒸馏（`teacher_name_or_path == student_name_or_path`）时，`update_teacher_weights()`会把`weight_source`设为EMA状态（[student_actor.py 第 442–450 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_actor.py#L442-L450)），按`teacher_update_freq`把EMA权重同步给教师；如果`use_ema_teacher`打开，学生actor在`fit()`里维护EMA（[第 329–330 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_actor.py#L329-L330)、[第 400 行](https://github.com/PraMamba/KDFlow/blob/657c26a17b32475a4b782233e18bcb15159f70be/kdflow/ray/train/student_actor.py#L400)）。这条路线的"教师"因此既可以是外部冻结模型，也可以是学生的EMA副本，后者在on-policy下变成一个移动的目标。

### 4.6 KDFlow的边界

KDFlow的设计选择与verl MOPD相反：教师不返回logprobs，而是返回hidden states；学生侧必须加载教师`lm_head`，默认路径下直接物化全词表logits（可开启`chunked_loss_size`走分块计算以压低峰值显存）。好处是教师不需要实现top-k logprobs接口，学生可以直接算完整词表KL，也方便接入DSKD这类跨tokenizer算法；代价是hidden states的传输与显存开销、教师词表对齐的复杂度，以及多教师串行带来的吞吐限制。此外，代码里存在对SGLang内部函数名的monkey patch、长度固定为2的`hidden_queue`以及on-policy rollout JSONL缺少清理策略等工程耦合点，部署长跑任务时需要额外留意。

## 五、ms-swift DFT与Channel Loss：没有教师的"蒸馏"邻域

### 5.1 DFT：对每个token的CE乘`exp(-CE)`

DFT的入口是`enable_dft_loss`（[swift/trainers/arguments.py 第 136 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/arguments.py#L136)，Megatron侧在[swift/megatron/arguments/megatron_args.py 第 639 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/arguments/megatron_args.py#L639)）。HF/Swift Trainer路径在`Seq2SeqTrainer.compute_loss()`里，当`enable_dft_loss`、`loss_scale`、`enable_channel_loss`或sequence parallel任一条件成立时，会把`labels`从`inputs`里pop出来，改走`per_token_loss_func()`（[swift/trainers/seq2seq_trainer.py 第 123–168 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/seq2seq_trainer.py#L123-L168)）。`per_token_loss_func()`的核心只有几行（[swift/trainers/utils.py 第 99–114 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/utils.py#L99-L114)）：

```python
def per_token_loss_func(outputs, labels, enable_dft_loss: bool = False, **kwargs):
    logits = outputs.logits
    logits = logits.float()
    labels = torch.roll(labels, shifts=-1, dims=-1).view(-1)
    logits = logits.view(-1, logits.shape[-1])
    labels = labels.to(logits.device)
    loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction='none')
    if enable_dft_loss:
        with torch.no_grad():
            target_probs = torch.exp(-loss)
        loss *= target_probs
    return loss
```

这里的权重`exp(-loss)`就是模型对目标token的预测概率`p(y|x)`；它在`torch.no_grad()`下计算，阻断权重因子`exp(-CE)`上的一阶求导链（去掉`-CE * exp(-CE) * grad(CE)`这一导数项），因此**对logits的梯度等价于`stopgrad(p(y|x)) * grad(CE)`**。代入几档数值就能看清它的缩放规律：模型已经学会的token（`p=0.990`，`CE=0.010`）有效损失贡献只有`0.010`；预测概率落在`p=0.368`（`CE=1.000`）处时，有效贡献`CE * exp(-CE)`取到峰值`e^{-1} ≈ 0.368`；极难或异常token（`p=0.010`，`CE=4.605`）虽然CE很大，但乘上`0.010`后有效贡献被压回`0.046`。DFT由此减少已学会token上的无效更新，也压低极高CE的异常或噪声token的梯度占比；"中等难度"只是对这条权重曲线峰值落在`CE=1`处的直观刻画。

Megatron-SWIFT路径在`MegatronTrainer.loss_func()`里做同一件事（[swift/megatron/trainers/trainer.py 第 50–66 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/megatron/trainers/trainer.py#L50-L66)）：`losses = output_tensor.float()`、`loss_mask = labels != -100`，若`enable_dft_loss`则`losses = losses * torch.exp(-losses.detach())`，再按mask求sum。这里`output_tensor`已经是per-token loss（由模型/训练栈给出），所以DFT只是逐元素缩放；`loss_scale`在其后乘上，最后把`[sum(loss), sum(mask)]`一起做DP/CP的all-reduce。两边都没有引入新的集合通信，DFT的额外计算就是一次`exp`与一次逐元素乘。

### 5.2 Channel Loss：只监控，不改梯度

`enable_channel_loss`同样会让`compute_loss()`进入per-token分支，但它的作用是把每个样本的`channel`字段对应的token loss累积到`metrics[f'loss_{channel}']`，再在日志阶段跨卡汇总。数据侧的channel在`Template.encode()`里从样本的`chosen.channel`写入`encoded['channel']`（[swift/template/base.py 第 630–632 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/template/base.py#L630-L632)）；packing时`channel`从字符串变成列表（[第 656–672 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/template/base.py#L656-L672)，`packing_row`里`channel`单独处理为`[x.get(key) for x in row]`）。训练时，`Seq2SeqTrainer.compute_loss()`按`cu_seqlens`（packing用`position_ids`计算，非packing用`arange`）把token loss切成样本段，取当前段的channel，把对应mask上的loss喂给`MeanMetric`（[swift/trainers/seq2seq_trainer.py 第 174–184 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/seq2seq_trainer.py#L174-L184)）。

Channel Loss在训练循环里的实际代码只有这一段（节选自[swift/trainers/seq2seq_trainer.py 第 174–184 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/seq2seq_trainer.py#L174-L184)）：

```python
if self.args.enable_channel_loss:
    metrics = self.custom_metrics[mode]
    masks = torch.roll(labels, shifts=-1, dims=-1).view(-1) != -100
    if self.template.padding_free:
        cu_seqlens = self.get_cu_seqlens(text_position_ids, inputs.get('logits_to_keep'))
    else:
        cu_seqlens = torch.arange(0, labels.shape[0] + 1) * labels.shape[1]
    for i in range(cu_seqlens.shape[0] - 1):
        channel = None if channels is None else channels[i]
        slice_ = slice(cu_seqlens[i], cu_seqlens[i + 1])
        metrics[f'loss_{channel}'].update(outputs.loss[slice_][masks[slice_]])
```

这段只调用`metrics[...].update(...)`，没有任何地方把metric结果写回`outputs.loss`；而且该分支位于第166–172行之后，因此`metrics[f'loss_{channel}']`统计的是**经过DFT与`loss_scale`缩放后的per-token loss**，而非必然是原始未加权CE。最终用于反传的仍是`loss = outputs.loss.sum() / num_items_in_batch`，因此`loss_<channel>`曲线变化只反映对应数据分组在当前加权目标下的均值波动，训练目标本身并未新增优化项。

`MeanMetric`在[swift/metrics/utils.py 第 73–112 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/metrics/utils.py#L73-L112)：`update()`把tensor变成Python标量/计数保存在本地，不在每步通信；`compute()`在日志时把`[state, count]`做`all_reduce(SUM)`再算均值。`SwiftMixin.compute_custom_metrics()`（[swift/trainers/mixin.py 第 912–940 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/mixin.py#L912-L940)）先`all_gather_object`收集各rank的metric key集合并补齐缺失项，避免不同rank的channel集合不同导致集合通信挂起，然后逐个`compute()`。因此**Channel Loss对梯度没有影响**，只回答"数学、代码、通用等每个channel的loss分别是多少、谁在涨"。若要让channel参与加权，ms-swift提供了独立的`loss_scale`：数据集里给样本指定`loss_scale`，训练端在DFT之后把`loss_scale`按causal shift对齐后乘到per-token loss上（[seq2seq_trainer.py 第 170–172 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/seq2seq_trainer.py#L170-L172)），这时才会影响梯度。

DFT的5档数值缩放规律、HF `Seq2SeqTrainer.compute_loss()`的只读分流与`label_smoother`旁路，以及Megatron-SWIFT的等价实现可以用下图对照：

<div align="center">
  <img src="./pics/dft-channel-loss-mechanics.svg" alt="ms-swift DFT逐token权重曲线数值机制与Channel Loss只读分流路径" width="100%">
</div>

### 5.3 与SFT其他特性的交互

DFT只对逐token的loss做pointwise变换，因此与packing、padding-free、sequence parallel、ZeRO、LoRA等特性天然兼容：它不依赖`cu_seqlens`，不需要额外通信，也不改动参数分片。它有一个容易被忽略的交互：若启用了`label_smoother`，`compute_loss()`最后会走`label_smoother(outputs, labels, shift_labels=True)`，而不是对DFT后的per-token loss求和（[seq2seq_trainer.py 第 195–210 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/seq2seq_trainer.py#L195-L210)），此时DFT计算出的`outputs.loss`会被旁路；同理，自定义`compute_loss_func`如果不用`outputs.loss`，DFT也不会生效。

### 5.4 为什么把它放进"蒸馏"对照

把DFT/Channel Loss和MOPD/KDFlow放在一起，最大的价值是明确"教师信号在哪"。在verl MOPD里，教师信号是`teacher_logprobs`/`teacher_ids`，来自独立教师服务器；在KDFlow里，教师信号是`teacher_hiddens`，来自教师SGLang engine；在ms-swift DFT里，**没有任何教师**，只有标签和模型自己的CE。Channel Loss更进一步，连loss都不改，只做统计。因此严格说，ms-swift的DFT/Channel Loss属于"token级损失重加权与监控"，不属于知识蒸馏；把它们放进同一张表可以看清"在线蒸馏"的两种常见工程落点，同时避免把DFT说成教师蒸馏、把Channel Loss当成加权损失。

如果确实要在ms-swift里做教师蒸馏，`rlhf_type='gkd'`才是对应的入口：`swift/arguments/rlhf_args.py`里有`teacher_model`、`teacher_model_server`、`gkd_logits_topk`等配置（[第 42–84 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/arguments/rlhf_args.py#L42-L84)、[第 218–224 行](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/arguments/rlhf_args.py#L218-L224)），支持本地教师或远端教师服务；该路径与DFT/Channel Loss相互独立，下文结论仅适用于DFT与Channel Loss。

## 六、机制对比与取舍

把三条路线的关键机制放在一张表里：

| 维度 | verl MOPD | KDFlow | ms-swift DFT/Channel Loss |
| --- | --- | --- | --- |
| 学生轨迹生成者 | 学生rollout服务器（vLLM/SGLang），on-policy | on-policy用SGLang rollout；off-policy/SFT用数据集 | 数据集（SFT） |
| 教师信号 | 教师推理服务器返回top-k logprobs或采样点logprob | 教师SGLang engine返回hidden states | 无 |
| 教师与学生的tokenizer关系 | 同一套tokenizer，教师按学生prompt+response前向 | 同tokenizer直接对齐；跨tokenizer需DSKD/simple_ctkd | 不适用 |
| 合并层 | `distillation_ppo_loss`：loss级相加，或转policy gradient | 学生侧`training_step`的KD loss；可混CE | token级CE乘`exp(-CE)`；`loss_scale`可再乘 |
| 多教师路由 | `data_source`等字段 → `AsyncTeacherLLMServerManager` → 每教师LB | `teacher_routing_key` → `MultiTeacherActorGroup`逐组wake/forward/sleep | 不适用 |
| 多教师并发 | 各教师独立服务器并行服务 | 教师组顺序执行，显存峰值低但吞吐受限 | 不适用 |
| 教师侧输出 | 少量top-k标量/ID | hidden states（中等通信量） | 无 |
| 学生侧额外开销 | 无（直接复用actor logits；top-k可走`use_chunked_topk`或VeOmni融合） | 额外加载教师`lm_head`，默认物化全词表logits（可走`chunked_loss_size`分块） | 一次`exp`与乘法 |
| 是否有RL/IS/advantage | 有，复用PPO训练器与rollout correction | 无，监督式KD | 无，SFT |
| 分布式要点 | FSDP/Ulysses SP切top-k；Megatron TP需vocab-parallel KL | FSDP2 + Gloo gather + CUDA IPC权重同步；teacher prefill在SGLang侧 | 与普通SFT相同；packing/SP/CP/ZeRO兼容 |
| 典型场景 | 多领域on-policy RL，希望任务奖励与蒸馏共同驱动 | 以最近学生轨迹做KD，追求全词表分布对齐 | 不引入教师、只想调整SFT的token权重或观察各channel收敛 |

从取舍上看：

- **如果目标是"任务奖励 + 教师信号"共同优化，且希望多教师按数据源切换**，verl MOPD的路线更自然：教师是独立推理服务，可以在不改actor结构的情况下横向扩展；top-k模式把教师输出压到最小，适合长上下文和较大k。代价是要维护教师资源池、每样本一次教师RPC，以及`teacher_model`默认key这类配置陷阱。
- **如果目标是"用教师完整词表分布教学生"，或需要跨tokenizer蒸馏**，KDFlow的hidden-state路线更直接：教师只做prefill，学生侧用教师`lm_head`还原全词表分布；DSKD/simple_ctkd还能处理词表不一致。代价是学生侧多了`lm_head`、显存和通信压力，多教师目前只能串行。
- **如果根本没有教师，只想在SFT中抑制已学会token的权重、强调中等难度token，或观察不同channel的loss**，ms-swift的DFT/Channel Loss足够轻量：不引入教师和额外通信，与packing/SP/ZeRO兼容；但它不提供"向另一个分布对齐"的能力，不能替代蒸馏。
- **top-k KL与token-level loss的选择**：token-level estimator（k1/k2/k3）通信最小、实现最简单，但只能利用采样token的信息；top-k forward KL提供分布信息，适合教师概率质量集中在少数token上的场景，但需要教师支持`prompt_logprobs`并暴露top-k，且学生侧要处理top-k之外的截断与clamp。KDFlow的hidden-state方案本质上是"用更大的通信量换取完整词表KL"，并顺带绕开教师top-k接口。

## 七、源码基线与范围说明

本文涉及的源码引用固定在四个commit：

- verl：`10db40d0da4d59150bb389960b77585f81a89b8d`（`https://github.com/volcengine/verl`），当前基线包含`tests/workers/test_distillation_topk_symmetry_on_cpu.py`、`test_chunked_topk_log_probs_on_cpu.py`、`test_megatron_distillation_only_on_cpu.py`等CPU蒸馏单测，并已接入VeOmni融合kernel与top-k overlap诊断；
- KDFlow（公开fork）：`657c26a17b32475a4b782233e18bcb15159f70be`（`https://github.com/PraMamba/KDFlow`），当前基线包含`kdflow/loss/chunked_loss.py`分块损失实现，仓库内无`tests/`测试目录；
- ms-swift：`637e8daff7fa787fed005c00e3bd8446758eea77`（`https://github.com/modelscope/ms-swift`），HF路径位于`swift/trainers/seq2seq_trainer.py`、`swift/metrics/utils.py`与`swift/template/base.py`，Megatron路径位于`swift/megatron/trainers/trainer.py`；
- VeOmni：`e25c72f7c31ad7c315ff3a7ac628e75e50d3105f`（`https://github.com/ByteDance-Seed/VeOmni`），`chunk_topk_distill_function`位于`veomni/ops/kernels/cross_entropy/chunk_topk_distill.py`。

本文所有机制分析与张量字节计算均基于上述固定commit的源码阅读和数学推导，未在GPU集群上运行分布式训练、吞吐基准或峰值显存实测；ms-swift的GKD实现细节、KDFlow的DSKD跨tokenizer对齐质量以及on-policy/off-policy蒸馏效果对比不在本文范围内。

## 参考

- [HybridFlow veRL 原文浅析](../verl/readme.md)：verl的整体架构与HybridFlow设计。
- [16 个开源 RL 框架的异步训练基础设施横向调研](../async-rl-training-landscape/readme.md)：跨框架的rollout、权重同步与一致性比较。
- [verl 异步 rollout 的恢复、版本准入与权重同步](../verl/async-rollout-recovery/readme.md)：rollout侧的abort/resume、版本准入与IS记账。
- [ms-swift 的 MCore Bridge 与多维并行](../../torch/ms-swift-parallelism/readme.md)：ms-swift的多维并行与MCore Bridge实现。
- [verl 源码（fixed commit）](https://github.com/volcengine/verl/tree/10db40d0da4d59150bb389960b77585f81a89b8d)、[KDFlow 公开 fork 源码（fixed commit）](https://github.com/PraMamba/KDFlow/tree/657c26a17b32475a4b782233e18bcb15159f70be)、[ms-swift 源码（fixed commit）](https://github.com/modelscope/ms-swift/tree/637e8daff7fa787fed005c00e3bd8446758eea77)、[VeOmni 源码（fixed commit）](https://github.com/ByteDance-Seed/VeOmni/tree/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f)。

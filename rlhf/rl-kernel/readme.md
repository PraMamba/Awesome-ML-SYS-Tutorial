# RL-Kernel：RL执行层的算子调度、执行合约与权重桥

前阵子我在读训推不一致的材料时，反复遇到同一个困惑：把rollout的logprob和训练重算的logprob拿来一比，偏差出现了，可接下来该怪谁？怪vLLM的采样kernel，怪训练侧fused logp的归约顺序，怪batch布局里的padding，还是怪权重同步时少刷了一个张量？只要rollout用TP、训练用FSDP，任何单独的kernel都不是"那个原因"：偏差是整条路径上所有算子、归约、表示与逻辑输入叠加出来的结果。RL-Kernel想回答的正是这个问题，它没有把自己做成另一个训练框架，而是把RL执行拆成五块：算子实现、dispatch、执行合约、权重桥与alignment验证，并把"训练重算的selected-token logprob与rollout记录的old logprob之差"当作一条可以单独度量的合约。

就规模而言，RL-Align/RL-Kernel在`rl_engine/`下有91个非测试Python文件（15,880行）、`csrc/`下有15个C++/CUDA文件（6,354行）、`tests/`下有46个Python测试文件（15,191行），配套[`runtime-dispatch.md`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/runtime-dispatch.md#L1-L31)与[`ws2_cross_config_logprob_drift_contract.md`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L1-L180)两份设计文档，本文沿着源码与这两份文档把执行层逐块拆开来看。

路线如下：

1. 先把"执行层"拆开：定义selected-token logprob漂移`dlogp`、四类漂移来源、最小对齐原则，以及五个组成模块各自拥有什么。
2. 再看GRPO一轮里权重版本、张量与比较点如何流动，以及WS1（单算子数值合约）与WS2（跨配置端到端合约）的分工。
3. 沿代码读平台、算子与dispatch、alignment、executor contract、weights bridge、orchestration与csrc。
4. 最后给出不变量/失败暴露表、与训练引擎/推理引擎的边界，以及WS2在基线处"哪些已实现、哪些还只是RFC"。

照例感谢把算子语义、容差表和权重桥写成可读接口的作者们，也感谢群里一起讨论"KL不涨但logprob已经错了"的几位大哥。

## 1. 先定义"执行层"：RL-Kernel到底拥有什么

### 1.1 从dlogp开始：跨配置不一致不是单一算子问题

在PPO/GRPO这类RL后训练里，一次参数更新之前，最直接的信号不是reward，也不是梯度的范数，而是同一批token在两条路径上的selected-token logprob差：

```text
dlogp = train_recomputed_logp - rollout_old_logp
```

WS2设计文档把这条量定义为**主度量**，并且限定只在active response/action token上计算；prompt token、padding token与被mask的response位置都不进入聚合。它同时要求比较是"teacher-forcing"的：训练侧只对已经采样出的rollout序列打分，不重新采样、不重新生成token。这个限定听起来很苛刻，但它把"logprob对不上"从算法问题里剥离出来：如果checkpoint、模型版本、输入token ids、选中的action token、attention mask、action mask、tokenizer版本、padding语义、position id / cache-position元数据都相同，而在任何optimizer step之前`train_recomputed_logp`与`rollout_old_logp`已经对不上，那么失败就应归类为`infrastructure`、`precision`、`mask`、`tokenizer`或`serving-path`漂移，而不应先去调reward或学习率。

零更新时的期望是三件事同时成立：`train_recomputed_logp ≈ rollout_old_logp`、`ratio0 = exp(dlogp) ≈ 1`、`approx_kl0 = masked_mean(exp(dlogp) - 1 - dlogp) ≈ 0`。WS2还给出了几组诊断量：`clipfrac0`（只看`dlogp`本身会不会把PPO clip触发）、`mean_abs_dlogp`、`p95_abs_dlogp`、`p99_abs_dlogp`、`max_abs_dlogp`。这些量的分工是：`max_abs_dlogp`是主合约的判定输入，其余是定位长尾和是否触发clip的辅助信号；聚合KL诊断指标虽然有用，但不能替代主合约，因为在训练-推理不匹配的早期阶段，聚合KL可能看起来依然平稳，而token级概率已经不一致了。这个判断直接影响后面所有设计：单靠聚合KL监控可能掩盖早期的token级偏差，必须把selected-token的`dlogp`单独拿出来比较。

量级上，`dlogp`与PPO的clipping是连着的。举一个按公式推算的量级例子：若某个token的`dlogp = 0.1`，则`ratio0 ≈ 1.105`，离开`[0.8, 1.2]`还有距离；若`dlogp = 0.25`，`ratio0 ≈ 1.284`，已经会被常见PPO clip区间截断，此时哪怕还没有做任何更新，`clipfrac0`也会非零。这解释了WS2为什么强调"在optimizer step之前"比较：如果`dlogp`在step 0就已经把ratio推到clip边界，后面的梯度解释就全乱了。

容差方面，WS2明确不另立一张表，而是继承WS1（issue #108）按dtype与算子类别定义的阈值。基线里的[`tolerance_contract.json`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/tolerance_contract.json#L1-L30)对`logprob`类别给出`float32: atol=1e-5, rtol=0`、`bfloat16: atol=5e-2, rtol=0`、`float16: atol=5e-3, rtol=0`。WS2进一步说明：这个阈值是"基础设施合约"的门槛，不是"所有小于该值的漂移都无害"的证明；下游reward轨迹、训练KL、评估胜率等只能作为严重性与根因排序的信号，不能替代零更新logprob合约。

### 1.2 四类漂移来源与最小对齐

为了避免把所有不一致都归成"数值噪声"，WS2把来源分成四类，并给出了每一类要回答的问题：

| 来源类别 | 它回答的问题 | 典型例子 |
| --- | --- | --- |
| 算术调度漂移（arithmetic schedule） | 两侧是否用不同浮点运算顺序计算了数学等价表达式？ | 融合attention与未融合attention；不同FlashAttention/SDPA后端；融合RMSNorm与分解实现；编译器重排；不同matmul epilogue；不同accumulation dtype |
| 归约与集合通信漂移（reduction/collective） | 两侧是否因归约顺序、并行拓扑或并发执行不同而得到不同结果？ | TP logits的collective路径与训练不同；FSDP reduce-scatter/all-gather改变累加顺序；按不同shard边界做局部归约；loss/logprob在通信之前还是之后归约 |
| 量化与反量化漂移（quantization/dequantization） | 两侧是否用了不同的数值表示或量化策略？ | rollout只量化权重而训练用bf16/fp16；group size不同；KV cache量化策略不同；scale计算/校准数据不同；反量化位置不同 |
| 逻辑输入与元数据漂移（logical input/metadata） | 两侧是否在打分同一条逻辑序列，且mask/位置语义一致？ | tokenizer版本、tokenization策略、attention mask、action mask、padding方向、显式position ids、cache positions、sequence ids、packed-sequence元数据、serving请求格式化 |

这四类不是并列的四个"可能原因"，而是一个有先后顺序的排除法：逻辑输入类如果不干净，后面的比较根本无效，必须先修；在逻辑输入一致之后，才看算术、归约、量化三类。WS2给出的决策规则也是按顺序的：先看pre-update selected-token logprob是否匹配；如果`max_abs_dlogp`违反#108阈值但下游短期看着健康，仍归为基础设施漂移；如果KL/ratio先动而gradnorm/update norm后动，倾向基础设施或logprob管道；如果gradnorm/update norm先动而KL后动，才更像算法调参；如果只有部分rank漂移，先查rank放置、shard边界、collective算法、本地active token数与mask；如果pre-update logprob干净而reward先升后崩，才归因到算法、reward hacking、数据或KL控制。相关条款见[`ws2_cross_config_logprob_drift_contract.md` L181-L300](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L181-L300)与[L395-L435](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L395-L435)。

**最小对齐**是这套合约的执行原则：保持rollout与训练在语义上完全一致，然后只对齐满足selected-token logprob合约所需的最小数值层。它不要求所有内部张量、kernel、归约或执行调度都相同；如果生产路径已经满足#108的logprob容差，就不需要再改。相反，逻辑正确性不能放松：checkpoint/权重版本、token ids、mask、tokenizer语义、必要的position元数据必须严格一致，任何逻辑输入不一致都让实验作废，而不是"可接受的数值漂移"。围绕这个原则，WS2给了从L0到L5的对齐阶梯：

| 层级 | 动作 | 生产含义 |
| --- | --- | --- |
| L0语义一致 | 让逻辑输入与模型版本精确可比 | 每个case必须满足 |
| L1可观测合约 | 保持两条生产路径不变，只比较selected-token logprob | #108通过就停在这里 |
| L2来源隔离 | 一次只改一个声明的knob，定位最小充分漂移源 | 只做诊断，不改生产 |
| L3局部对齐 | 对齐或修复一个算子、collective、元数据字段或表示策略 | L1失败时首选的生产修复 |
| L4分层对齐 | 只对齐相互作用的成对或连续层边界 | 单一局部改动不够时使用 |
| L5全量/逐位对齐 | 强制大范围相同路径或参考实现 | 诊断兜底，不是默认退出标准 |

这个阶梯的意思是：如果你能只对齐一个logp reduction就通过合约，就不应该顺手把attention backend、cache policy、TP/FSDP拓扑全改成一样；反过来，如果生产路径本来就通过合约，也不应该因为内部张量不逐位相等就判定失败。这套说法会在2.3节与5.3节和基线代码的实际实现状态对照，因为截至`0965ef4`，WS2的"typed experiment model + 自动化grid/配对runner"仍然主要停留在RFC，落地的是它的若干积木。

### 1.3 五块拼图与所有权边界

把RL执行拆成五个可独立验证的部件，是理解RL-Kernel的最短路径。

| 部件 | 负责什么 | 对应代码 | 不负责什么 |
| --- | --- | --- | --- |
| 算子实现 | 用CUDA/Triton/PyTorch实现同一语义的logp、linear logp、batch-invariant logp、ratio/KL、GRPO loss、attention、det_gemm、RMSNorm、RoPE、embedding、lm_head、SwiGLU、pack等 | `rl_engine/kernels/ops/` | 模型结构、训练循环、优化器状态 |
| 调度 | 按平台与优先级从后端枚举中选第一个可加载、可实例化的实现，并缓存/跳过失败项 | `rl_engine/kernels/registry.py`、`sampling.py` | 不做数值比较，不定义容差 |
| 执行合约 | 定义rollout阶段与训练阶段的结果对象、版本字段、rollout payload到训练批的转换、无缓存reference/reward打分与paged-KV基线 | `rl_engine/executors/training_contract.py`、`stateless_executor.py`、`paged_kv_baseline.py`、`vllm_sampler.py` | 不拥有optimizer/backward调度，也不自动判定WS2通过 |
| 权重桥 | 用publish → import → acknowledge/reject → release生命周期在训练worker与rollout worker之间交接完整权重更新，带版本、张量元数据与SHA-256 | `rl_engine/executors/bridge.py`、`rollout.py` | 不做跨节点/RDMA，也不支持TP分片布局（基线显式阻断） |
| alignment与验证 | 提供参考算子、tol合约、算子检查CLI、模型包装器，把"候选实现vs gold"的数值差异变成可复现报告 | `rl_engine/testing/`、`rl_engine/kernels/gtest/`、`rl_engine/alignment/`、`scripts/check_operator.py` | 不拥有tokenizer/mask逻辑；WS2的自动配对比较尚未落地 |

表1：RL-Kernel的五个部件与所有权边界。代码位置以基线commit为准。

把这五块放在一起，就能回答文章题目的后半句"哪些逻辑属于RL执行层、哪些属于训练引擎"：**RL-Kernel拥有"算得对不对"的算子实现与容差、拥有"算的是哪一份权重"的版本化交接协议、拥有"把rollout数据折成训练批"的合约类型、拥有"同一输入下两侧logprob该差多少"的度量口径；它不拥有模型的前向/反向图、优化器step、ZeRO/FSDP的分片调度，也不拥有vLLM的调度与KV管理。**训练引擎（DeepSpeed、FSDP、Megatron）决定权重怎么切、梯度怎么归约、optimizer怎么走；推理引擎（vLLM、SGLang等）决定请求怎么批、KV怎么分页、采样怎么实现。RL-Kernel的代码里确实带有一个`DeepSpeedTrainingWorker`与一个`RolloutExecutor`，但它们更像是"可运行的集成参考 + 阶段合约的样例实现"，而不是要替代上游训练/推理引擎；WS2文档也明确说`DeepSpeedTrainingWorker.train()`仍然自己构造`old_logps`，它不是一个WS2比较器。

## 2. 场景：GRPO一轮里的版本、张量与比较点

### 2.1 一轮GRPO的执行剖面

把一次GRPO更新摊开看，RL-Kernel的五块拼图分别落在这些位置：

1. **Rollout阶段**：[`VLLMSharedPrefixSampler`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/vllm_sampler.py#L77-L124)把每个prompt复制`num_generations`次（不直接用vLLM的`n`参数），以保持同一prompt的字节一致、最大化prefix cache命中；[`RolloutExecutor.generate_candidates`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L159-L174)调vLLM得到规范化后的`NormalizedRolloutCandidate`，再返回带`normalized_outputs`的payload。
2. **阶段边界**：`RolloutStageResult(iteration, weight_version, payload, started_at, finished_at, metrics)`把这一轮rollout的结果与权重版本绑在一起；训练worker的`TrainingStageResult`记录它消费的`consumed_weight_version`与训练后发布的`published_weight_version`。
3. **训练阶段**：[`DeepSpeedTrainingWorker.train`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/deepspeed_trainer.py#L129-L190)从rollout payload或合成批次里构造`SyntheticRLKernelBatch`，用`linear_logp`算子算current logps，构造ratio、clipped surrogate与reference KL，`engine.backward`与`engine.step`，再递增版本号；`publish_weights`通过权重桥把新权重发布出去。
4. **权重回传**：rollout worker用`WeightConsumer.import_update(manifest)`导入、用`WeightInstallAdapter`安装到推理引擎、`acknowledge`后才更新`active_weight_version`；失败则`reject`，不把active version切过去。
5. **比较点**：`dlogp`的比较发生在optimizer step之前，在同一条已被采样出的token序列上做teacher-forcing打分；`StatelessForwardExecutor`就是为这种"无缓存、只做一次full-sequence forward的参考/奖励打分"准备的。

<div align="center">
  <img src="./pics/rl-kernel-grpo-bridge-flow.svg" alt="RL-Kernel GRPO一轮执行剖面：阶段合约、WeightBridge状态机与WS2 RFC边界" width="100%">
</div>

图注：GRPO一轮中RL-Kernel的执行合约边界、WeightBridge状态机、基线缺口与WS2 RFC目标态边界。实线框对应基线已存在的代码路径；底部虚线框对应WS2合约要求的`dlogp`自动配对比较，目前只有`StatelessForwardExecutor`/`StatelessScoringWorker`等积木，尚无`PairedRunner`自动配对。依据：`vllm_sampler.py` L77-L124、`training_contract.py` L21-L54、`rollout.py` L54-L191、`deepspeed_trainer.py` L129-L247、`bridge.py` L84-L160 / L1527-L1623 / L2631-L2659。

这个剖面里最容易被误读的是"版本"：`weight_version`是训练侧发布的单调递增整数，桥要求`publish`的version严格大于该bridge实例上最近一次发布的version；rollout侧把`manifest.weight_version`记成`active_weight_version`。但`RolloutStageResult`的`weight_version`与`TrainingStageResult`的`consumed_weight_version` / `published_weight_version`只是合约字段，当前代码并没有一个跨进程的强制校验器；如果上游编排（vime/slime或某个RL循环）传错版本、或者rollout消费了与`consumed_weight_version`不符的数据，RL-Kernel只能提供字段、不能替调用方担保。这一点在WS2里被列为后续的`identity validator`与provenance需求，而不是已经落地的能力。

### 2.2 WS1与WS2的分工：单算子合约与跨配置合约

把"logprob不一致"拆成WS1与WS2，是RL-Kernel最有价值的分类。

- **WS1（issue #108，单机/单算子数值合约）**关心的是：给定同一组张量，某个候选实现（CUDA/Triton）与PyTorch gold的差异是否落在per-dtype、per-op-class的容差内；同一行batch在不同batch/padding布局下是否保持不变（`batch_invariance: atol=0, rtol=0`）；梯度是否传播正确。它绑定的是"算子实现"。对应代码是`rl_engine/kernels/gtest/`、`scripts/check_operator.py`、`tests/test_tolerance_contract.py`、`test_op_checks.py`等。
- **WS2（issue #111，跨配置end-to-end）**关心的是：rollout用一套并行/精度/kernel配置，训练重算用另一套配置，在tokenizer、mask、serving、rollout、training recomputation全部串起来之后，selected-token logprob是否仍然满足WS1的阈值。它绑定的是"执行路径"而不是单个算子，且把逻辑输入、算术调度、归约拓扑、量化策略分开归因。

两者的关系是"WS2继承WS1的容差，但不重复WS1的算子级测试"：WS1保证每个算子在自己的测试输入上正确；WS2负责保证这些算子组合到rollout与训练两条路径后，最终`dlogp`在active token上满足同一个阈值。这也是为什么WS2文档说"本RFC定义一个独立的数值容差表之外的东西"：它只定义度量、归因、最小对齐与roadmap，阈值仍然来自#108的`tolerance_contract.json`。

### 2.3 基线实现的地图：已落地与RFC

在`0965ef4`上，WS2的**已落地积木**是：

- 容差表与`load_contract`：`rl_engine/kernels/gtest/tolerance.py`、`tolerance_contract.json`。
- 单算子交叉验证：`op_checks.py`、`operator_specs.py`、`operator_inputs.py`、`scripts/check_operator.py`。
- 用户可选的logp policy：`resolve_logp_op_type()`把`auto/deterministic/batch_invariant/...`映射到op type；`TorchRLTrainingConfig`在构造时校验。
- 无缓存打分：[`StatelessForwardConfig` / `StatelessForwardInputs` / `StatelessForwardResult` / `StatelessForwardExecutor`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/stateless_executor.py#L22-L209)、`StatelessScoringWorker`、`build_stateless_inputs_from_rollout_payload`、`attach_stateless_scores_to_payload`。
- 生成路径的基线：[`PagedKVScoringBaseline`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/paged_kv_baseline.py#L85-L180)，用paged KV cache做full-sequence scoring，供"无缓存打分vs生成长驻KV"对比。
- 阶段与版本：[`RolloutStageResult`、`TrainingStageResult`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L21-L54)、`make_rollout_result`、`objective_reference_logps`。
- 权重桥：[`WeightUpdateManifest`、`TensorDescriptor`、`WeightLayout`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1359-L1441)、4种传输与5种vLLM安装适配器、[`RolloutExecutor.update_weights`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L54-L87)。
- 设置/环境：`runtime-dispatch.md`描述的SM90实验门控与优先级已经在`registry.py`实现。

WS2文档里**还没落地**的（该文档自己也列在"The missing pieces"）是：typed experiment model（`SemanticIdentitySpec`、`ScorerSpec`、`KnobDefinition`、`ExperimentDefinition`、`ExperimentCase`、`AlignmentSample`、`AlignmentResult`、`ResultCube`）、实际值provenance、严格scoring payload、FSDP score-only adapter、生命周期感知的knob materializer、`GridPlanner`、pair runner / `RuntimeTools`、`PairedRunner`、结果cube与analyzer。用`git grep`在基线的`rl_engine/`、`tests/`、`examples/`、`scripts/`里搜这些符号均为零命中。**这两份材料容易被混读成"WS2已经是一个自动对比器"：设计文档的Framework Upgrade Overview与before/after图描述的是目标态，不是基线实现；正文与后续判断都必须按这个区分来读。**

## 3. 工程代码I：平台、算子与调度

### 3.1 Platform与设备上下文

平台层很小：[`rl_engine/platforms/constants.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/platforms/constants.py#L1-L112)定义`DeviceType`、`BackendLib`等枚举，[`device.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/platforms/device.py#L1-L55)在模块导入时构造`device_ctx`单例，靠`torch.cuda.is_available()`与`torch.version.hip`区分CUDA / ROCm / CPU。这里没有运行时切换：设备检测结果在进程生命周期内固定；`get_preferred_dtype()`目前是硬编码策略，ROCm返回bfloat16、CUDA返回float16。[`kernels/ops/base.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/base.py#L10-L19)负责加载编译扩展`_C`：导入失败时`_EXT_AVAILABLE=False`、`_C=None`，并打印一条warning，之后CUDA op在构造时会`raise RuntimeError`，从而让注册表回退到下一个后端。这套"枚举 + 单例 + 编译扩展可用性"的组合，使同一份Python代码可以在CPU-only测试、CUDA与ROCm构建之间切换，而不需要改调用方。

### 3.2 KernelRegistry：按平台与优先级选后端

`KernelRegistry`是执行层唯一的内核调度入口。它的核心是一个`{platform: {op_type: [OpBackend, ...]}}`的嵌套优先级表（[`registry.py` L171-L290](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L171-L290)），[`get_op(op_type, device=None)`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L376-L402)按平台拿到候选列表，依次尝试：命中`_instance_cache`就返回；在`_failed_backends`里就跳过；否则用`importlib`动态加载并实例化；构造抛异常也记入失败集合，最终全部失败才`raise RuntimeError`。[`_load_backend`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L419-L436)还区分"后端模块本身缺失"与"`rl_engine`内部模块的ImportError"：后者会被视为内部bug直接抛出，不会静默回退，这个细节避免把内部拼写错误吞成一次"正常fallback"。

后端枚举并不是"所有名字都真的有实现"（[`OpBackend` L26-L111](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L26-L111)）。基线里的`FLASHINFER`、`TRITON_GENERIC`、`ROCM_AITER`、`ROCM_CK`指向的模块路径在仓库里没有对应文件（`git ls-tree`无命中），因此它们会稳定地加载失败并回退到后续候选；这类占位值在当前版本更多是保留扩展位，而不是可用能力。真正会被优先路由的后端包括`CUDA_FUSED_LOGP_GENERIC`、`TRITON_GRPO_LOSS`、`PYTORCH_GRPO_LOSS`、`TRITON_LINEAR_LOGP`、`PYTORCH_LINEAR_LOGP`、`CUDA_DETERMINISTIC_LOGP`、`TRITON_BATCH_INVARIANT_LOGP`、`CUDA_BATCH_INVARIANT_LOGP_SM90`、`FLASH_ATTN`、`CUDA_DETERMINISTIC_ATTENTION`、`CUDA_DET_GEMM`、`TRITON_DET_GEMM`等。

硬件相关的高优先级插入集中在`_adjust_priority_for_hardware`，下面这段摘自[`rl_engine/kernels/registry.py` L330-L355](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L330-L355)：

```python
# rl_engine/kernels/registry.py L330-L355（节选）
tma_compiled = _EXT_AVAILABLE and hasattr(_C, "fused_logp_sm90")

sm90_logp_enabled = os.getenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP") == "1"
if sm90_logp_enabled and tma_compiled and cc_major in (9, 10, 12):
    logger.info(
        f"Detected TMA-capable architecture (SM{cc}); "
        "prioritizing experimental fused TMA LogP kernel."
    )
    logp_list = self._priority_map["cuda"]["logp"]
    if OpBackend.CUDA_FUSED_LOGP_SM90 not in logp_list:
        logp_list.insert(0, OpBackend.CUDA_FUSED_LOGP_SM90)

# The fused linear-logp SM90 kernel uses TMA bulk-tensor copies built
# for sm_90a -- gate strictly on cc_major == 9 (Hopper), not >= 9.
linear_logp_compiled = _EXT_AVAILABLE and hasattr(_C, "fused_linear_logp_sm90")
if linear_logp_compiled and cc_major == 9:
    ll_list = self._priority_map["cuda"]["linear_logp"]
    if OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90 not in ll_list:
        ll_list.insert(0, OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90)
```

这段代码解释了三件事。第一，**普通fused logp的SM90路径是实验性的**：只有显式设置`RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP=1`，且扩展里确实编译了`fused_logp_sm90`、设备计算能力major为9/10/12时，才把它插到`logp`优先级首位；否则CUDA默认先用`CUDA_FUSED_LOGP_GENERIC`。`docs/design/runtime-dispatch.md`描述的就是这个口径，与实际代码一致。第二，**linear logp的SM90路径是默认优先的**，但门槛更严：TMA bulk-tensor复制面向`sm_90a`，所以只允许`cc_major == 9`；即使扩展编译了，A100上也不会选。第三，**`batch_invariant_logp`、`embedding`、`lm_head`也采用同样的"符号存在 + cc==9"门控**；这些插入都是硬件的实测能力判断，而不是"越新越好"的盲目优先。

调用方看到的另一个入口是[`resolve_logp_op_type`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L114-L158)。它先把用户写的backend名规范化（`auto/default/fused/generic` → `logp`，`deterministic/batch_invariant` → `logp_deterministic`等），再检查`require_batch_invariant`：如果`require_batch_invariant=True`且用户给的是`auto`，自动改成`logp_deterministic`；如果用户显式给了非deterministic的别名，直接`ValueError`。这一步的好处是把"用户策略"与"注册表op type"分开：`TorchRLTrainingConfig`在构造时只调用这个解析函数来验证配置，真正选哪个类由`get_op`决定；WS2文档的映射表里`logp.backend`对应`resolve_logp_op_type()`的aliases，也是这个原因。

<div align="center">
  <img src="./pics/rl-kernel-ops-dispatch.svg" alt="RL-Kernel三层算子对齐与调度链：构建宏、C++扩展符号与KernelRegistry运行期门控" width="100%">
</div>

图注：从`setup.py`构建宏到`csrc/ops.cpp`导出符号，再到`KernelRegistry`运行期硬件门控与优先级分流的完整链路。`setup.py`在编译期只检查`KERNEL_ALIGN_FORCE_SM90`与源文件存在性，严格的`cc_major == 9`门控位于`registry.py`运行期；`attention`与`attn`两条op type相互独立，4个无文件占位枚举在加载时稳定回退。依据：`setup.py` L216-L248、`csrc/ops.cpp` L303-L389、`registry.py` L114-L252 / L326-L436。

### 3.3 算子实现：同一语义、多套后端

算子层的组织原则是"同一组方法签名，背后是不同的kernel实现"。以logp为例，[`NativeLogpOp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/pytorch/loss/logp.py#L9-L115)是PyTorch参考实现，提供`forward_fp32`、`apply`、`apply_fp32`、`indexed_out`、`online_out`等一整套变体；CUDA的[`FusedLogpGenericOp`/`FusedLogpSM90Op`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/cuda/loss/logp.py#L12-L130)提供同样的接口；Triton的`TritonBatchInvariantLogpOp`则用一次online softmax计算selected logp并锁定归约顺序。金标准（gold）固定来自`rl_engine.kernels.ops.pytorch`，这也是issue #108的规则。

对RL训练最关键的几个算子族，代码里各有不同的"省掉什么"：

**Linear LogP**：[`FusedLinearLogpSM90Op`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/cuda/loss/linear_logp.py#L784-L819)直接计算`log_softmax(hidden @ W^T + b)[target]`，不物化`[N, V]` logits；它要求`KERNEL_ALIGN_FORCE_SM90=1`构建、SM90设备、bf16 hidden/weight，其他情况回退到Triton或native（设计说明见[`docs/operators/linear-logp.md`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/operators/linear-logp.md#L1-L80)）。为什么值得为它单独做一个算子？以`G=256`、`L=512`、`V=128,256`、bf16为例按元素字节数估算，一个`[G, L, V]` logits张量占`256 * 512 * 128,256 * 2 bytes ≈ 31.3 GiB`；即便只算前向这一份，也足以把一张80GB卡推向OOM。linear logp把LM head投影和selected-token logprob融合在片上完成，直接绕过这道显存墙，这也是vime官方博客讨论的核心场景（其端到端收益数字来自该文报告）。

linear logp还承担了跨配置合约里的一个具体边界：词表并行（TP）时，每个rank只持有`[V_local, D]`的LM head分片，必须传入`tp_group`、`vocab_start_index`、`global_vocab_size`。`native`实现里的`_validate_tp_vocab_partition`会`all_gather`各rank的`[start, end)`，下面这段摘自[`rl_engine/kernels/ops/pytorch/loss/linear_logp.py` L106-L144](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/pytorch/loss/linear_logp.py#L106-L144)：

```python
# rl_engine/kernels/ops/pytorch/loss/linear_logp.py L106-L144（节选）
dist = _require_distributed_initialized()
local_end = vocab_start_index + local_vocab_size
local_range = torch.tensor([vocab_start_index, local_end], device=device, dtype=torch.long)
ranges_t = [torch.empty_like(local_range) for _ in range(dist.get_world_size(tp_group))]
dist.all_gather(ranges_t, local_range, group=tp_group)

ranges = sorted((int(r[0].item()), int(r[1].item())) for r in ranges_t)
expected_start = 0
for start, end in ranges:
    if end <= start:
        raise ValueError(f"invalid TP vocab shard range [{start}, {end}).")
    if start != expected_start:
        raise ValueError(
            "TP vocab shards must form a contiguous [0, V) partition; " f"got ranges={ranges}."
        )
    expected_start = end

covered_vocab_size = expected_start
global_size = torch.tensor(
    [
        1 if global_vocab_size is not None else 0,
        0 if global_vocab_size is None else int(global_vocab_size),
    ],
    device=device,
    dtype=torch.long,
)
global_sizes_t = [torch.empty_like(global_size) for _ in range(dist.get_world_size(tp_group))]
dist.all_gather(global_sizes_t, global_size, group=tp_group)
invalid_sizes = [
    int(value[1].item())
    for value in global_sizes_t
    if int(value[0].item()) and int(value[1].item()) != covered_vocab_size
]
if invalid_sizes:
    raise ValueError(
        "global_vocab_size must match the TP vocab partition size: "
        f"got {invalid_sizes[0]}, covered {covered_vocab_size}."
    )
return covered_vocab_size if global_vocab_size is None else int(global_vocab_size)
```

这段校验不是可有可无的防御：它要求各rank的vocab分片恰好拼成连续的`[0, V)`，并且每个声明`global_vocab_size`的rank都与实际覆盖范围一致；不全、重叠或有缺口都会在第一次调用时抛`ValueError`。从WS2的视角看，这正是"逻辑输入/布局元数据必须先对齐"的一个具体例子：TP词表分片边界如果错了，后面算子内部算得再准也没有意义。文档里`logp.tp_layout`被列为必须记录provenance的knob之一，原因也在这里。

<div align="center">
  <img src="./pics/rl-kernel-linear-logp-memory.svg" alt="Linear LogP张量形状与显存墙对比：非融合Logits路径与融合TP分片路径" width="100%">
</div>

图注：非融合logits路径与融合`linear_logp`路径在张量形状、显存占用、TP词表分片校验及WS1容差边界上的对照。上方数值基于`G=256, L=512, V=128,256, D=4,096`（示意维度）按bf16算术估算；底部汇总`tolerance_contract.json`阈值与`issue-108-session-log.md` L470-L482记录的`triton-linear_logp` H100观测结果。

**Batch-Invariant LogP**：[`TritonBatchInvariantLogpOp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/triton/loss/batch_invariant_logp.py#L182-L206)用one-pass online softmax（[kernel L13-L37](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/triton/loss/batch_invariant_logp.py#L13-L37)），一个program处理一个token row，按固定tile顺序读vocab并更新`(m, s)`，最后`output = z_target - lse`；docstring明确写它用"locked reduction order"来满足batch-invariance（对同一行logits/target，单独算、换batch位置、换邻居行都要得到相同结果）。这个算子的存在理由与RL的packing/padding直接相关：同一段rollout序列可能在不同batch里被放在不同位置，如果logprob依赖batch形状或归约顺序，训练侧的ratio就会随batch布局变化，`dlogp`也就不可比。对应的容差合约把`batch_invariance`单独设为`atol=0, rtol=0`，这是这类实验得以成立的前提。

**GRPO Loss与Ratio-KL**：[`TritonGRPOLossOp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/triton/loss/grpo_loss.py#L58-L140)把ratio与KL的计算委托给[`TritonRatioKLOp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/triton/loss/ratio_kl.py#L204-L217)（logits → ratio/KL的online softmax，带解析反向到`policy_logits`），reward归一化交给`_group_norm_kernel`，clipped surrogate与reference-KL归约则是上层的PyTorch薄层；`_build_bounds`强制`samples_per_prompt`与`group_boundaries`二选一，`samples_per_prompt < 2`、`num_sequences`不能整除、group size超过`_MAX_GROUP_SIZE=1024`都会直接报错。这样一来，`group_boundaries`的CSR语义（从0开始、以`num_sequences`结束、每组至少一个序列）在进入Triton kernel前就被检查，错误不会变成kernel里的越界读写。

**Attention**：`attention` op type在CUDA上优先[`DeterministicAttentionOp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/cuda/attention/deterministic_attn.py#L71-L101)（全FP32 scores/P、标准softmax，支持`key_padding_mask`），再回退到`NativeAttentionOp`；`attn` op type才是`FLASH_ATTN`/`TRITON_GENERIC`/`PYTORCH_ATTN`这条路径。两个op type的区分，正好对应"需要严格确定性时用`attention`，通用高性能时用`attn`"的配置策略。

### 3.4 对齐测试与容差合约

WS1的基础设施在[`rl_engine/kernels/gtest/`](https://github.com/RL-Align/RL-Kernel/tree/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest)：[`tolerance_contract.json`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/tolerance_contract.json#L1-L30)存阈值，[`tolerance.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/tolerance.py#L10-L17)只负责加载，[`operator_specs.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/operator_specs.py#L34-L177)定义每个算子族的gold与候选，[`operator_inputs.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/operator_inputs.py#L1-L322)生成确定性输入，[`op_checks.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/op_checks.py#L93-L290)跑候选、比较输出与梯度、汇总报告，[`scripts/check_operator.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/scripts/check_operator.py#L68-L120)提供命令行入口。

容差解析的逻辑很直白：`_resolve_tolerance`先看`arch_overrides[arch_key][op_class][dtype]`，有就用，没有再回退到`accuracy.default[op_class][dtype]`；[`_compare_case_outputs`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/op_checks.py#L251-L287)用这对`(atol, rtol)`调`torch.allclose`比较每个输出的fp32版本。基线的`arch_overrides.sm90`目前是空对象，所以SM90与通用架构共享default表；`batch_invariance`是独立顶层项，测试直接要求零容差。下面这段摘自[`rl_engine/kernels/gtest/op_checks.py` L404-L424](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/op_checks.py#L404-L424)：

```python
# rl_engine/kernels/gtest/op_checks.py L404-L424
def _resolve_tolerance(
    contract: Mapping[str, Any],
    *,
    op_class: str,
    dtype: torch.dtype,
    arch_key: str | None = None,
) -> tuple[float, float]:
    dtype_name = _dtype_name(dtype)
    if arch_key is not None:
        arch_values = (
            contract["accuracy"]
            .get("arch_overrides", {})
            .get(arch_key, {})
            .get(op_class, {})
            .get(dtype_name)
        )
        if arch_values is not None:
            return float(arch_values["atol"]), float(arch_values.get("rtol", 0.0))

    values = contract["accuracy"]["default"][op_class][dtype_name]
    return float(values["atol"]), float(values.get("rtol", 0.0))
```

`operator_specs.py`里每个`OperatorSpec`都显式写了`gold_path`、`gold_method`、`candidate_paths`与`grad_input_names`（[`OP_SPECS` L34-L177](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/operator_specs.py#L34-L177)）。例如[`batch_invariant_logp`的spec L161-L177](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/gtest/operator_specs.py#L161-L177)的gold是`NativeBatchInvariantLogpOp`的`apply`，候选是PyTorch/Triton/CUDA-SM90；`linear_logp`的gold是`NativeLinearLogpOp`，候选是PyTorch/Triton/CUDA-SM90，梯度输入名是`hidden`与`lm_head_weight`。这样做的一个直接后果是：容差合约按`op_class`分组，而`linear_logp`复用了`logprob`类别；仓库里的[`docs/contributing/issue-108-session-log.md` L470-L482](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/contributing/issue-108-session-log.md#L470-L482)记录了一个仍然存在的已知边界：`triton-linear_logp`在`1x2x4096x1024`的bf16 case上，forward绝对误差达到`4.76e-1`（相对误差约`2.96e-3`），超过了`logprob`的`atol=5e-2`（`passed=False`），同case下两个被检梯度（`hidden`与`lm_head_weight`）误差均为`0.0`（`passed=True`），因此该suite当时被有意标成"未通过"，结论是`linear_logp`包含大尺寸bf16矩阵乘，可能需要operator-specific gold policy或专用容差，而不是沿用普通logprob阈值。这个例子说明容差合约本身也是需要审计的工程对象。

`scripts/check_operator.py`把这条链路做成了CLI：`--op`选算子、`--candidate`选候选（`pytorch/cuda/cuda-sm90/triton/...`）、`--dtype`、`--device`、`--arch-key`、`--check-grad`等；`run_operator_suite`对每个候选返回`CandidateReport`，`passed`要求所有case/output都通过。GPU CI里真正执行哪些候选与case由[`ci/run_gpu_ci.sh`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/ci/run_gpu_ci.sh)与测试文件决定；本文的本地验证覆盖CPU侧（见第6节），CUDA与Triton数值路径依赖GPU与编译扩展。

### 3.5 Alignment：把模型输出折成selected logprob

算子与容差解决的是"给定logits/token，logprob算得对不对"；但在真实训练里，输入往往是一个HuggingFace风格的模型对象，它的输出可能是裸`Tensor`、带`logits`键的`Mapping`、带`.logits`属性的`ModelOutput`，也可能是`tuple`/`list`。`rl_engine/alignment/model_wrappers.py`就是这层适配：`extract_logits`按上述顺序尝试提取ndim≥2的张量，无法提取时抛`TypeError`；`PolicyModelWrapper`的`forward`直接委托给内部模型，`forward_logits`调`extract_logits`，`selected_logprobs`先按`logits_start`/`logits_end`在倒数第二维（token位置维）切logits，再调用`selected_logprobs_reference`；`ReferenceModelWrapper`继承它，额外在构造时冻结参数、切到`eval()`，并在`forward_logits` / `selected_logprobs`外套`torch.no_grad()`。

真正定义"gold"数值的是`rl_engine/testing/reference_ops.py`里的`selected_logprobs_reference`：先把logits上采到fp32、除以temperature、`log_softmax`，再gather目标token，mask外的位置填0，最后转成`output_dtype`。这个实现刻意保持简单与fp32内部计算，作为所有算子候选的对照；`PolicyModelWrapper.selected_logprobs`只是它面向模型对象的薄封装。

```python
# rl_engine/testing/reference_ops.py L40-L47
scaled_logits = logits.float() / float(temperature)
log_probs = torch.log_softmax(scaled_logits, dim=-1)
selected = torch.gather(log_probs, dim=-1, index=gather_token_ids.unsqueeze(-1)).squeeze(-1)

if active_mask is not None:
    selected = selected.masked_fill(~active_mask.to(device=selected.device), 0.0)

return selected.to(dtype=output_dtype)
```

这层封装的价值在于把"模型输出的格式差异"吸收掉，让WS1的算子检查与WS2的scorer可以用同一个`selected_logprobs`口径；它的边界同样要讲清楚：`extract_logits`只负责找到logits，`_slice_logits`只按位置切，`selected_logprobs_reference`只做temperature、softmax与mask；tokenizer版本、chat template、attention mask/action mask的构造、padding方向、position id / cache-position元数据都不在这一层。WS2把这些列为logical input合约的一部分，必须在调用alignment层之前就对齐；alignment层不能替调用方校验"这是不是同一条序列"。`tests/test_alignment_model_wrappers.py`覆盖了`extract_logits`的多格式、`Policy/Reference`的冻结与no_grad、`selected_logprobs`与参考实现的一致性。

## 4. 工程代码II：执行合约、权重桥与编排

### 4.1 阶段合约：RolloutStageResult与TrainingStageResult

在[`training_contract.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L21-L54)里，阶段边界被定义成两个frozen dataclass加一个`Protocol`：

```python
# rl_engine/executors/training_contract.py L21-L54
@dataclass(frozen=True)
class RolloutStageResult:
    """Result consumed by training workers."""

    iteration: int
    weight_version: int
    payload: Any
    started_at: float
    finished_at: float
    metrics: Mapping[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return self.finished_at - self.started_at


@dataclass(frozen=True)
class TrainingStageResult:
    """Result produced by training workers."""

    iteration: int
    consumed_weight_version: int
    published_weight_version: Optional[int]
    metrics: Mapping[str, Any]
    started_at: float
    finished_at: float

    @property
    def duration_seconds(self) -> float:
        return self.finished_at - self.started_at


class TrainingWorker(Protocol):
    def train(self, rollout: RolloutStageResult) -> TrainingStageResult: ...
```

这两个对象的价值在于把"版本"变成阶段接口的一部分：rollout侧报出自己用的是哪个`weight_version`，训练侧报出自己消费了哪个版本、发布了哪个版本；[`make_rollout_result`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L307-L322)负责填时间戳与metrics。[`TorchRLTrainingConfig`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L57-L82)是本地worker与DeepSpeed worker共享的配置，默认`num_prompts=1`、`samples_per_prompt=2`、`prompt_len=4`、`completion_len=8`、`vocab_size=64`、`hidden_dim=32`，并在`__post_init__`里调用`resolve_logp_op_type`主动验证`logp_backend`与`require_batch_invariant_logp`的组合是否合法。这是一个很小的设计，但把"配置错误在构造期暴露"而不是"跑到forward才发现"落实到了类型层。

[`RolloutBatchMixin`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L84-L155)负责把rollout payload转成训练批：先尝试从payload中抽取candidate groups、reward groups、reference logp groups；若候选组存在，就在reward/reference logp组与候选组形状匹配时把它们带进batch，否则回退到合成的`SyntheticRLKernelBatch`；如果完全抽不到token groups，就退回确定性合成数据。这个fallback是为了让训练worker在rollout引擎尚未就绪或payload格式不完整时仍能跑通循环，但它也带来一个可观察的语义：训练批里的`rewards` / `ref_logps`可能来自payload，也可能来自合成数据，`batch.metadata`会用`reward_source` / `reference_logp_source`标明来源；[`objective_reference_logps`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L959-L969)在缺少payload reference logp时用`current_logps.detach() - 0.02`作为占位。这些占位值对集成测试有意义，对真实训练则必须由上游提供真实值；这也是WS2文档反复强调"先确认逻辑输入与来源"的原因。

### 4.2 StatelessForwardExecutor与PagedKVScoringBaseline

WS2要比较rollout侧与训练侧的selected-token logprob，首先需要一个"不做生成、只对已有序列做teacher-forcing打分"的执行器。[`StatelessForwardExecutor`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/stateless_executor.py#L93-L209)就是为此而生的：

```python
# rl_engine/executors/stateless_executor.py L22-L49
@dataclass(frozen=True)
class StatelessForwardConfig:
    """Configuration for no-cache reference/reward model scoring."""

    mode: StatelessForwardMode = "both"
    use_cache: bool = False
    attention_backend: StatelessAttentionBackend = "flash_attention_2"
    reject_kv_cache_outputs: bool = True
    detach_outputs: bool = True
    return_token_scores: bool = False
    max_batch_size: Optional[int] = None
    temperature: float = 1.0
    output_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        if self.mode not in {"reference", "reward", "both"}:
            raise ValueError("mode must be 'reference', 'reward', or 'both'")
        if self.use_cache:
            raise ValueError("StatelessForwardConfig.use_cache must be False")
        if self.attention_backend not in {"flash_attention_2", "sdpa", "eager", "model_default"}:
            raise ValueError(
                "attention_backend must be 'flash_attention_2', 'sdpa', 'eager', "
                "or 'model_default'"
            )
        if self.max_batch_size is not None and self.max_batch_size <= 0:
            raise ValueError("max_batch_size must be greater than zero")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be greater than zero")
```

`score`的流程是（[`score` L113-L209](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/stateless_executor.py#L113-L209)）：校验输入形状/mask/device；在`_temporarily_configure_stateless_model`里临时设置`use_cache=False`与`attention_backend`；在`torch.no_grad()`下跑一次full-sequence forward；如果`flash_attention_2`因依赖缺失或后端不支持而失败，会自动改用`eager`重试，并把`attention_backend_requested` / `attention_backend_fallback`写进metrics；随后检查是否有KV cache输出，若有且`reject_kv_cache_outputs=True`则直接`ValueError`；最后按`mode`调`score_reference_logprobs`或`score_rewards`，`detach_outputs`为真时断开梯度。`StatelessForwardResult`只暴露`reference_logps`、`rewards`、`token_scores`与metrics，不暴露KV cache。这组检查把"无缓存teacher-forcing"从口头约定变成了构造器与运行期都能验证的约束：`completion_mask`不能从位置0开始、必须至少有一个active token、reference模式要求`seq_len >= 2`（[`_validate_inputs` L440-L471](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/stateless_executor.py#L440-L471)）；这些条件直接对应next-token对齐与mask语义。

[`build_stateless_inputs_from_rollout_payload`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L386-L451)负责把rollout payload里的candidate token ids拼成dense `[B, S]`输入：`prompt_len`默认1，按`prompt_token_id`填prompt位，`completion_mask`只标生成段；若`prompt_len=None`，则使用payload里的真实prompt token ids。它把候选顺序、prompt截断与completion mask都显式化，避免把prompt和completion拼在一起后只能靠猜测区分边界。[`StatelessScoringWorker`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L325-L357)把`StatelessForwardExecutor`包成一个可挂在`RolloutStageResult`之后的阶段：`score(rollout)`调executor，把结果通过`attach_stateless_scores_to_payload`写回payload，并在metrics里带上`scoring_backend=stateless`、`scoring_mode`、`scoring_zero_kv_cache`、`scoring_attention_backend`等字段。

与它对照的是[`PagedKVScoringBaseline`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/paged_kv_baseline.py#L85-L180)：它用`PagedKVScoringConfig`预留paged KV cache（key/value cache、block table、sequence lengths、blocks per sequence等），`score`会用`use_cache=True`跑full-sequence forward，并统计cache与metadata的字节数。它的定位在docstring里写得很清楚：不是vLLM引擎，而是一个本地、可复现的"generation风格paged-KV打分"基线，用来和stateless打分比较显存、KV输出与行为；它不会被注册为`attention_backend`，也不处理生成循环。有了这两个执行器，WS2的"同一序列、同一mask、一侧无缓存teacher-forcing、一侧生成长驻KV"的比较才有共同的API，但这仍然只是"打分器"层的基础，不是自动grid与provenance。

### 4.3 WeightBridge：publish、import、acknowledge、release

权重桥是RL-Kernel里最大的单文件（2,684行），但它对外暴露的协议很小：发布方`publish(model, weight_version, metadata) -> WeightUpdateManifest`，消费方`import_update(manifest) -> Mapping[str, Tensor]`、`acknowledge(update_id)`、`reject(update_id, reason)`、`release(update_id)`。`WeightUpdateManifest`是不可变记录，包含`update_id`、`source_worker`、`source_rank`、`weight_version`、`transport`、`tensors: Mapping[str, TensorDescriptor]`、`created_at`与`metadata`；`TensorDescriptor`记录名字、形状、dtype、stride、device、numel、nbytes与SHA-256。

桥的可支持边界写得很明确，而且与WS2的跨配置场景有直接张力。下面这段摘自[`rl_engine/executors/bridge.py` L84-L107](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L84-L107)：

```python
# rl_engine/executors/bridge.py L84-L107
def validate_supported(self) -> None:
    if self.kind not in _SUPPORTED_LAYOUT_KINDS:
        raise WeightBridgeUnavailableError(
            f"weight layout {self.kind!r} is not supported by this bridge. "
            "Publish a gathered full-state update or implement a layout-aware "
            "transport before exposing it to rollout workers."
        )
    if self.tensor_parallel_size != 1:
        raise WeightBridgeUnavailableError(
            "tensor-parallel weight layouts are not supported by this bridge. "
            "Publish a complete per-consumer layout or add a tensor-parallel adapter."
        )
    if self.node_count != 1 or self.rdma_enabled:
        raise WeightBridgeUnavailableError(
            "multi-node/RDMA weight transport is not implemented. Use same-node "
            "local/shared-memory transport or add an RDMA/NCCL transport first."
        )
    if self.world_size < 1 or self.rank < 0 or self.rank >= self.world_size:
        raise WeightManifestValidationError(
            f"invalid weight layout rank/world_size: rank={self.rank}, "
            f"world_size={self.world_size}"
        )
    if self.data_parallel_size < 1:
        raise WeightManifestValidationError("data_parallel_size must be >= 1")
```

这段`validate_supported`在每次[`_validate_manifest`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1654-L1694)时都会被调用，因此以下情况会在import/acknowledge时显式失败，而不是静默广播半份权重：`kind`不是`full-state`/`replicated`；`tensor_parallel_size != 1`；`node_count != 1`或`rdma_enabled=True`；`rank`越界或`data_parallel_size < 1`。这同时说明两件事：第一，WS2的核心场景"rollout TP=2、训练FSDP"在**权重桥**这一层还没有现成支持，桥只能传同节点、TP=1的完整state；如果上游要跑TP rollout，`VLLMSamplerConfig`里可以设`tensor_parallel_size`，但把训练权重按TP布局送到rollout仍然需要额外的adapter/transport，或者按`WeightLayout`的要求发布完整的per-consumer布局。第二，多节点/RDMA未实现是代码中的硬阻断：[`make_weight_bridge`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L2631-L2659)遇到`multi-node`、`rdma`、`nccl-rdma`会直接抛出`WeightBridgeUnavailableError`。

生命周期状态转换在[`LocalTensorCopyBridge`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1508-L1633)里最完整。下面这段摘自[`bridge.py` L1527-L1571](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1527-L1571)，展示publish的版本校验、克隆与描述符构造；`acknowledge`的检查在[L1592-L1607](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1592-L1607)：

```python
# rl_engine/executors/bridge.py L1527-L1571（publish 节选）
def publish(self, model, *, weight_version, metadata=None):
    manifest_metadata = _validated_manifest_metadata(metadata)
    version = int(weight_version)
    if version <= self._latest_published_weight_version:
        raise WeightManifestValidationError(
            "weight_version must increase monotonically "
            f"(got {version}, latest {self._latest_published_weight_version})"
        )

    tensors = self._clone_state_dict(model)
    if not tensors:
        raise WeightManifestValidationError("model state_dict produced no tensors")

    descriptors = {
        name: TensorDescriptor.from_tensor(name, tensor) for name, tensor in tensors.items()
    }
    manifest = WeightUpdateManifest(
        update_id=str(uuid.uuid4()),
        source_worker=self.source_worker,
        source_rank=self.source_rank,
        weight_version=version,
        transport=self.transport,
        tensors=descriptors,
        created_at=time.perf_counter(),
        metadata=manifest_metadata,
    )
    self._updates[manifest.update_id] = _LocalUpdateRecord(
        manifest=manifest,
        tensors=tensors,
    )
    self._latest_published_weight_version = version
    return manifest
```

`publish`做三件事：校验版本单调递增；克隆`state_dict()`（跳过非Tensor，保留memory format）；为每个张量建`TensorDescriptor`并算SHA-256。`import_update`会先查记录、拒绝rejected/released状态、`_validate_manifest`（transport、version、tensor名字集合、每个descriptor、以及存储张量重新算出的checksum），然后克隆（local-clone）或建立别名（shared-memory/cuda-vmm）返回；`acknowledge`要求`import_count > 0`，再次校验后把状态置`acknowledged`并更新`active_weight_version`；`reject`不能在`acknowledged`之后调用；`release`清空张量并标记`released`，如果释放的是当前active update则清`active_update_id`。没有哪条路径允许"先acknowledge再import"，也没有哪条路径允许版本回退，这是"rollout不应读到半更新模型"这句话在状态机上的具体化。

传输层有四种：[`local-clone`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1508-L1694)（拷贝张量，测试/单进程基线）、[`shared-memory`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1696-L1883)（同节点CPU共享内存，import返回共享段别名，release负责close/unlink）、[`cuda-vmm`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L1993-L2350)（同节点GPU零拷贝：按256字节对齐打包、CUDA VMM分配、POSIX fd经Unix socket `SCM_RIGHTS`传给消费方、DLPack构造张量、校验SHA-256）、[`cuda-ipc`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L2371-L2590)（PyTorch `reduce_tensor` + CUDA IPC handle，WSL2等环境下可能失败）。四种传输共享同一套manifest/状态机/校验；`make_weight_bridge`按transport名字分发，对`multi-node/rdma/nccl-rdma`显式拒绝。`WeightLayout`的`kind`允许`full-state`或`replicated`；ZeRO-3只有在训练worker先导出gathered full-state view之后才允许发布（[`DeepSpeedTrainingWorker.publish_weights`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/deepspeed_trainer.py#L205-L247)会对`zero_stage >= 3`走`_export_zero3_full_state_model`，否则报错）。

### 4.4 vLLM适配器与RolloutExecutor

vLLM的热权重更新API跨版本不稳定，所以桥不反射探测私有API，而是把安装方式做成显式能力协商。[`VLLMWeightInstallAdapter`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L110-L188)接受三种路径：调用方传`install_callable(manifest, tensors)`；或引擎暴露`update_weights(request)`且调用方传`request_builder(manifest, tensors)`；或引擎暴露`install_weight_update`/`update_weights_from_manifest`/`load_weights_from_manifest`之一。三者都不可用时抛`WeightBridgeUnavailableError`，不会反射访问或修改vLLM私有属性。安装失败时上游会`reject`，若用了`request_builder`还会调它的`release`；成功后更新`active_weight_version`/`active_update_id`。

[`RolloutExecutor`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L22-L191)把这套能力组合成rollout侧的入口，下面这段摘自[`rollout.py` L54-L87](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L54-L87)：

```python
# rl_engine/executors/rollout.py L54-L87
def update_weights(self, manifest: WeightUpdateManifest) -> Mapping[str, torch.Tensor]:
    logger.info(
        "Importing weight update %s version=%s transport=%s",
        manifest.update_id,
        manifest.weight_version,
        manifest.transport,
    )
    previous_update_id = self.active_weight_update_id
    try:
        imported = dict(self.bridge.import_update(manifest))
        if self.weight_install_adapter is not None:
            self.weight_install_adapter.install(manifest, imported)
        self.bridge.acknowledge(manifest.update_id)
    except Exception as exc:
        try:
            self.bridge.reject(manifest.update_id, f"rollout weight install failed: {exc}")
        except Exception:
            logger.exception("Failed to reject weight update %s", manifest.update_id)
        raise
    self.shared_weights = imported
    self.active_weight_version = manifest.weight_version
    self.active_weight_update_id = manifest.update_id
    if previous_update_id is not None and previous_update_id != manifest.update_id:
        self.release_weight_update(previous_update_id)
    logger.info("Activated %s imported weight tensors.", len(self.shared_weights))
    return self.shared_weights
```

这段代码把"import → install → acknowledge → 切换active → 释放旧版本"的顺序定死了：install放中间，ack在install之后；任何异常都会走`reject`并把原异常抛出，不更新`shared_weights`与`active_weight_version`；成功后才释放旧update。`RolloutExecutor`还持有`logp_op_type`、`logp_op`、`attn_op`与`VLLMSharedPrefixSampler`，但[`execute_rollout`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L176-L191)目前仍是占位实现（只做`_prepare_kernels`并返回一个`{"status": "success", "device": ...}`，CPU下还把device写成了`"rocm"`），[`update_weights_via_ipc`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/rollout.py#L109-L123)也被显式禁用，要求调用方改走manifest路径。这些是基线里的真实缺口，不能把`RolloutExecutor`当成完整的rollout执行器。

### 4.5 训练worker、Ray管理与csrc边界

[`DeepSpeedTrainingWorker`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/deepspeed_trainer.py#L74-L190)是"把RL-Kernel的算子与合约接进一个训练引擎"的最小实现。它在构造时惰性导入DeepSpeed，先`_configure_cuda_home_from_python_packages`（从Python包目录里找nvcc与cuda.h，补`CUDA_HOME`/`PATH`/`LD_LIBRARY_PATH`），再构造`_EmbeddingLMHeadModel`、AdamW、`deepspeed.initialize`，并按设备取`_linear_logp`算子。`train`的流程是（[`deepspeed_trainer.py` L129-L190](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/deepspeed_trainer.py#L129-L190)）：

```python
# rl_engine/executors/deepspeed_trainer.py L129-L170（节选）
def train(self, rollout: RolloutStageResult) -> TrainingStageResult:
    started_at = time.perf_counter()
    batch, payload_metrics = self._batch_from_rollout_or_synthetic(rollout)
    training_model = _unwrap_training_model(self.engine, self.model)
    training_embedding = _embedding_layer(training_model)
    _validate_model_input_token_ids(
        batch.token_ids,
        vocab_size=training_embedding.num_embeddings,
    )
    # ... zero_grad ...
    with _linear_logp_parameter_context(
        self._deepspeed,
        training_model,
        zero_stage=self._deepspeed_zero_stage,
        world_size=self._engine_world_size(),
    ):
        current_logps = _extract_logps(
            self.engine(batch.token_ids.long()),
            training_model,
            batch.token_ids,
            batch.completion_mask,
            self._linear_logp,
            output_dtype=torch.float32,
        )
        old_logps = current_logps.detach() - 0.01
        ref_logps = objective_reference_logps(current_logps, batch)
        ratio = compute_policy_ratio(current_logps, old_logps, batch.completion_mask)
        unclipped = ratio * batch.advantages.float()
        clipped = torch.clamp(ratio, 0.8, 1.2) * batch.advantages.float()
        policy_loss = -torch.minimum(unclipped, clipped)
        kl = compute_reference_kl(current_logps, ref_logps, batch.completion_mask)
        loss = masked_mean(policy_loss + 0.01 * kl, batch.completion_mask)
        self.engine.backward(loss)
    self.engine.step()
    finished_at = time.perf_counter()
    published = self._next_published_weight_version(rollout.weight_version)
    # ... build TrainingStageResult ...
```

这段实现里有两个必须诚实标注的占位：`old_logps = current_logps.detach() - 0.01`是硬编码偏移，不是从rollout记录的old logprob来的；`clip=0.8/1.2`与`beta=0.01`也是硬编码，虽然`objective_reference_logps`已经会优先使用payload里的reference logp。它解释了WS2文档里那句"`DeepSpeedTrainingWorker.train()`仍然自己构造`old_logps`，它不是WS2比较器"：这个worker的用途是跑通一个训练step + 权重发布的最小闭环，真正的WS2训练侧scorer需要单独做一个只读adapter（`#130`负责完整FSDP/Megatron集成）。

[`RayActorManager`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/ray_actor_manager.py#L75-L150)是Ray生命周期的薄封装：`RayRuntimeConfig`、`RayActorOptions`、`RayWorkerSpec`、一个`_RayWorkerActor`通用shim通过`worker_factory`构造任意worker，`create_rollout_worker` / `create_training_worker`返回同步句柄（把`.remote()`包成`ray.get()`），`health_check`批量查询，`shutdown`终止全部actor；Ray仅在`ensure_runtime`时惰性导入，不用Ray的场景不承担启动成本。它不拥有调度算法，也不决定rollout与训练的拓扑，这些是上游编排（vime/slime或自定义driver）的责任。

`csrc`是前面所有Python包装器背后的原生层。基线有15个文件、6,354行：[`ops.cpp`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/csrc/ops.cpp#L303-L389)通过`PYBIND11_MODULE`注册了`fused_logp`/`fused_logp_sm90`/`fused_linear_logp_sm90`/`batch_invariant_logp_sm90`/多种linear-logp bf16 forward/backward/`rope_apply_sm90`/embedding/lm-head/`deterministic_logp*`/`prefix_shared_attention`/`det_gemm_*`/`rmsnorm_*`/`silu/swiglu_*`/`deterministic_attention_*`等符号；`setup.py`用`KERNEL_ALIGN_FORCE_SM90`、`KERNEL_ALIGN_DET_GEMM_SM90`、`KERNEL_ALIGN_USE_FAST_MATH`、`PYTORCH_ROCM_ARCH`等控制哪些源文件与gencode被编进去。SM90的5个`.cu`在非ROCm环境下只要设置了`KERNEL_ALIGN_FORCE_SM90=1`且对应源文件存在（`present_sm90`）就会加入编译，按当前设备计算能力拼接`f"{cc_major}{cc_minor}a"`作为gencode并定义`KERNEL_ALIGN_WITH_SM90`；编译期并不检查`cc_major == 9`，严格的`cc_major == 9`（Hopper）门控放在运行期的[`registry.py` L345-L372](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/registry.py#L345-L372)里；`ops.cpp`里对应的`m.def`也在`#if defined(__CUDACC__) || defined(KERNEL_ALIGN_WITH_SM90)`条件下才注册。于是编译产物、Python扩展符号、注册表硬件门控三者必须同时对齐：少任何一环，都会出现"枚举里有、注册表想用、但`_C`没这个符号"的情况，而`__init__`里的`RuntimeError`会把这种不一致变成显式失败，让注册表回退到下一个后端。下面这段摘自[`setup.py` L216-L232](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/setup.py#L216-L232)：

```python
# setup.py L216-L232（节选）
if not is_rocm:
    sm90_srcs = [
        "csrc/cuda/fused_logp_sm90.cu",
        "csrc/cuda/fused_linear_logp_sm90.cu",  # TMA + WGMMA fused linear log-prob
        "csrc/cuda/batch_invariant_logp_kernel_sm90.cu",  # TMA batch-invariant logp
        "csrc/cuda/rope_sm90.cu",  # RoPE rotate-half apply, gated to SM90 build
        # Single-card batch-invariant embedding/lm-head.
        "csrc/cuda/embedding_lm_head_sm90.cu",
    ]
    enable_sm90 = envs.env_flag(envs.KERNEL_ALIGN_FORCE_SM90)
    present_sm90 = [s for s in sm90_srcs if os.path.exists(s)]
    if enable_sm90 and present_sm90:
        tma_arch = f"{cc_major}{cc_minor}a"  # WGMMA/TMA require the arch-native 'a' variant
        cuda_sources.extend(present_sm90)
        nvcc_flags.append(f"-gencode=arch=compute_{tma_arch},code=sm_{tma_arch}")
        cxx_flags.append("-DKERNEL_ALIGN_WITH_SM90")
        extra_link_args.append("-lcuda")
```

## 5. 失败暴露与执行层边界

### 5.1 不变量与失败暴露

把前面的约定收拢成不变量，并标出它们的执行者与失败点：

| 不变量 | 由谁保证 | 失败如何暴露 |
| --- | --- | --- |
| 候选算子的输出/梯度与PyTorch gold在per-class/dtype容差内 | `gtest`容差表 + `op_checks` + `check_operator.py` | 报告`passed=False`、`max_abs_error`超`atol`；测试失败；`linear_logp` bf16的已知超差记录在issue-108 log |
| 同一行logits在batch/padding变化下逐位不变 | `batch_invariant_logp` / deterministic算子 + `batch_invariance atol=0`合约 | 单测/CI失败；注意普通`logp`不承诺batch invariance |
| `require_batch_invariant=True`不允许落到非deterministic logp | `resolve_logp_op_type` | 构造期`ValueError` |
| 缺扩展/缺依赖时按优先级回退，内部ImportError不吞 | `KernelRegistry.get_op` / `_load_backend` / `__init__` | 有符号就加载；缺符号的op构造`RuntimeError`；外部依赖缺失`logger.warning`后try下一个；`rl_engine`内部bug直接抛出 |
| 无缓存打分不产生KV cache、不改变模型状态 | `StatelessForwardExecutor` | `reject_kv_cache_outputs`抛`ValueError`；config构造拒绝`use_cache=True`；attention fallback写入metrics |
| 输入mask/completion语义对齐 | `_validate_inputs` | `completion_mask[:,0]=False`等违例抛`ValueError` |
| 权重更新完整、版本单调、校验和一致、状态转换合法 | `WeightBridge` / `_validate_manifest` / `_LocalUpdateRecord` | 版本不增、tensor名/描述符/checksum不符、未import就ack、ack后reject等均抛`WeightManifestValidationError` / `WeightUpdateRejectedError` |
| 权重布局受支持（full-state/replicated、TP=1、单节点、非RDMA） | `WeightLayout.validate_supported` | import/ack时`WeightBridgeUnavailableError`；`make_weight_bridge`对multi-node/rdma直接抛错 |
| rollout只在安装成功后切active version | `RolloutExecutor.update_weights` | install异常 → `reject`并重新抛出；active version不变 |
| 训练阶段版本可追踪 | `RolloutStageResult.weight_version` / `TrainingStageResult.consumed/published` | 只是合约字段；当前没有跨进程强制校验器（WS2的identity validator仍在roadmap） |
| stage结果duration / metrics可复现 | `RolloutStageResult` / `TrainingStageResult` / `make_rollout_result` | 字段必填；时间为`time.perf_counter()`，不是GPU计时 |

表2：RL-Kernel的主要不变量、执行者与失败暴露。表里"合约字段而非强制校验"这一行需要特别记住：`weight_version`被写进对象，但谁来保证传进`train()`的`RolloutStageResult`与训练worker实际加载的权重版本一致，是上游编排的责任，不是当前`training_contract.py`能自动检查的。

除了表中"显式失败"，还有几处"静默回退"需要读者自己确认：`KernelRegistry`的fallback只会warning，不会让调用方知道这次到底用了哪个后端；`StatelessForwardExecutor`的attention backend回退会写metrics，但如果调用方不看metrics，就不知道实际用了eager；`RolloutExecutor`的`shared_weights`在更换update时替换，旧version的`release`只有一句日志；`DeepSpeedTrainingWorker`的`old_logps`硬编码偏移不会报错，只会让训练目标偏离真实的on-policy ratio。判断一个后端是不是真的在用，最可靠的办法是读构造出的`_linear_logp` / `logp_op`类型（调试日志、metrics、或`type(...).__name__`），而不是相信配置名。

### 5.2 与训练引擎、推理引擎的边界

回到标题里的问题：RL-Kernel属于执行层，它把哪些逻辑留在自己这里，哪些交给别人？

| 关注点 | RL-Kernel负责 | 训练引擎（DeepSpeed/FSDP/Megatron）负责 | 推理引擎（vLLM等）负责 |
| --- | --- | --- | --- |
| 算子数学 | fused logp / linear logp / batch-invariant logp / ratio-KL / GRPO loss / attention / det_gemm / rmsnorm / rope / embedding / lm_head / swiglu / pack | 模型层与反向图 | 采样、paged attention、KV cache |
| 数值对齐 | WS1容差表、gold对照、批量不变性检查、算子检查CLI | 并行归约、混合精度、梯度累积 | 推理dtype、KV量化、采样参数 |
| 权重交接 | manifest/descriptor/checksum/状态机/本地传输/vLLM安装适配器 | ZeRO-3 gather full-state（通过bridge publish接口） | 热更新安装；vLLM私有API由适配器协商 |
| 阶段合约 | `RolloutStageResult`、`TrainingStageResult`、版本字段、payload抽取、stateless打分器 | 实际backward/step/optimizer、checkpoint | 生成循环、请求调度、prefix cache |
| 对齐流程 | WS1的单算子检查；WS2的度量口径、归因分类、最小对齐原则与部分积木 | FSDP/Megatron的score-only adapter（WS2待补） | rollout侧token/logprob provenance（WS2待补） |

表3：RL执行层与训练/推理引擎的职责划分。

这条边界也解释了为什么RL-Kernel的README里给出的是"operator library + weight sync infrastructure"，而不是"一个完整RL框架"：它可以在vime/slime这类编排器里被当作算子与桥来用，但真正的循环（谁在什么时候rollout、什么时候train、怎么处理stale、怎么做admission）在编排器里；真正的训练并行（TP/PP/EP/FSDP）在训练引擎里。WS2的roadmap之所以把`#130`（FSDP/Megatron训练集成）与`#127`（多卡环境）列为独立issue，也是因为"执行层已经能对齐单算子"与"端到端跨配置对齐"之间差的是训练侧scorer adapter与分布式运行环境，不是再写一个kernel。

### 5.3 已知限制

- **WS2的自动对比器尚未落地**：类型化experiment model、grid planner、paired runner、result cube、provenance回读、FSDP score-only adapter均未实现；基线只有WS2的合约文本与若干可组合积木（容差表、`StatelessForwardExecutor`、`resolve_logp_op_type`、`RolloutStageResult`、权重桥、单算子检查）。
- **权重桥不支持并显式阻断TP/多节点**：[`WeightLayout.validate_supported`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/bridge.py#L84-L107)对`tensor_parallel_size != 1`、`node_count != 1`、`rdma_enabled`直接拒绝；`make_weight_bridge`对`multi-node`/`rdma`/`nccl-rdma`直接抛错。WS2的"TP=2 rollout vs FSDP"在权重交接这一层没有现成支持。
- **`DeepSpeedTrainingWorker`不是WS2比较器**：`old_logps`是`current - 0.01`的硬编码占位，`clip`（`0.8/1.2`）与`beta`（`0.01`）同样写死，训练目标不消费rollout记录的`old_logps`；[`objective_reference_logps`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/executors/training_contract.py#L959-L969)虽会优先使用payload的reference logp，但在缺失时仍回退到`current - 0.02`（来源记在`batch.metadata`，需要读provenance字段确认），WS2文档明确将独立训练侧scorer adapter留给后续issue。
- **`RolloutExecutor.execute_rollout`仍是占位**：只做`_prepare_kernels`并返回success，CPU下device还写成`"rocm"`；`update_weights_via_ipc`被显式禁用。真正可用的rollout路径是`generate_candidates` + vLLM。
- **算子容差的已知缝隙**：`triton-linear_logp`在`1x2x4096x1024`的bf16 case上forward `max_abs=4.76e-1`超过`logprob`的`atol=5e-2`（`passed=False`，同case下两个被检梯度`hidden`与`lm_head_weight`误差均为`0.0`、`passed=True`，记录在[`docs/contributing/issue-108-session-log.md`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/contributing/issue-108-session-log.md#L470-L482)），尚需operator-specific gold/tolerance策略；`arch_overrides.sm90`为空，SM90与通用架构共享default表。
- **部分后端是占位**：`FLASHINFER`、`TRITON_GENERIC`、`ROCM_AITER`、`ROCM_CK`指向的模块在基线不存在，会在dispatch时加载失败并回退；ROCm侧当前主要可用的路径是Triton/PyTorch与`ROCM_FLASH_ATTN`，不能把枚举名当成已支持能力。
- **`GRPO` Triton的group size上限**：[`_MAX_GROUP_SIZE=1024`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/kernels/ops/triton/loss/grpo_loss.py#L18-L27)，超过会`ValueError`并提示使用tiled reduction kernel；`samples_per_prompt`必须至少为2，且`num_sequences`要能被整除。
- **WS1/WS2的容差解释**：`max_abs_dlogp`通过#108阈值代表基础设施合约满足，WS2文档将下游指标定位为严重性信号而非替代合约。

## 6. 验证范围与延伸阅读

本文的核验覆盖源码行号检查、纯CPU单测与链接检查；GPU训练、算子实测吞吐、真实vLLM热更新与NCCL通信不在本地CPU环境的验证范围内。

针对源码基线`0965ef488eaf7fce78f97be70c52d95de4895dcb`的`rl_engine/`与`tests/`目录，在CPU环境下执行两组`pytest`（设置`PYTHONDONTWRITEBYTECODE=1`与`-p no:cacheprovider`）：

```text
tests/test_tolerance_contract.py tests/test_kernel_registry.py \
tests/test_stateless_executor.py tests/test_stateless_training_contract.py \
tests/test_reference_ops.py tests/test_alignment_model_wrappers.py \
tests/test_paged_kv_baseline.py tests/test_operator_inputs.py tests/test_op_checks.py
-> 87 passed in 2.73s

tests/test_weight_sync_bridge.py tests/test_vllm_rollout_sampler.py \
tests/test_ray_actor_manager.py tests/test_grpo_loss.py
-> 78 passed in 11.26s
```

这两组测试覆盖了容差表（[`tests/test_tolerance_contract.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/tests/test_tolerance_contract.py#L1-L36)）、kernel registry的优先级与环境覆盖（[`tests/test_kernel_registry.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/tests/test_kernel_registry.py#L1-L121)）、stateless打分与输入构造、alignment wrapper、paged-KV baseline、算子输入/检查、权重桥生命周期（[`tests/test_weight_sync_bridge.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/tests/test_weight_sync_bridge.py#L1-L40)）、vLLM sampler配置、Ray actor管理与GRPO loss；CUDA/Triton数值核对、真实vLLM的`update_weights`安装、NCCL/多节点与DeepSpeed完整训练需要GPU与编译扩展环境。文中的31.3 GiB为按`256 × 512 × 128,256 × 2 bytes`手算的量级示例，WS1/WS2容差数值引自`tolerance_contract.json`与设计文档。

与仓库中其他文章的分工：跨框架的异步训练基础设施对比见[16个开源RL框架的异步训练基础设施横向调研](../async-rl-training-landscape/readme.md)；训练后端的FSDP2/Megatron细节见[五个训练框架的逐方法横向调研](../training-backend-landscape/readme.md)；本文聚焦RL-Kernel的执行层架构、算子调度、权重桥与WS2合约。RL-Kernel在仓库的`docs/operators/`与`docs/usage/`下还附有面向使用者的文档，可与本文源码走读对照参考。

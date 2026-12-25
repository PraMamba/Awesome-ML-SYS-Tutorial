# 训练精度对齐的六个层级：对照对象、容差来源与各框架留下的调试接口

假设你刚把一版GRPO跑起来，step 0的日志里`train/train_rollout_logprob_abs_diff`停在0.12，`train/ppo_kl`是3e-4，reward曲线暂时看不出异常。你会先去调KL系数，还是先停下来确认rollout的`old_logprobs`和训练端重算的logprobs到底有没有对齐？读完15个框架的精度测试实现、并按各自固定源码基线把入口和阈值逐一核对之后，我更倾向于先问：**这个0.12是谁和谁比出来的，比的是均值还是尾部分位，在什么dtype、什么拓扑、什么mask口径下比出来的。**（最初读这些测试时我也习惯先翻阈值，后来发现先固定对象和口径更省时间。）

本文基于15个框架固定commit的源码核对与一组纯CPU合成算例，把训练精度对齐拆成可操作的对象、口径和接口。算法侧的TIS/MIS与kernel对齐已有[slime团队那篇训推不一致公开文](../../rlhf/slime/mismatch/blog-cn.md)，五个训练框架的并行与状态横向比较见[同一个设计问题，五种工程答案](../../rlhf/training-backend-landscape/readme.md)，16个RL框架的异步编排见[让Token持续流动](../../rlhf/async-rl-training-landscape/readme.md)，本篇聚焦于回答"对照什么、在哪一层对照、接口留在哪里"。

文章按下面四条主线展开：

1. 将"对齐"拆成对象、两端、度量、容差与环境，给出六层对照对象以及容差的三种来源；
2. 用step-0的`dlogp`分布把六层串起来，给出一张跨框架能力矩阵；
3. 沿六类机制读源码：Miles与RL-Kernel的训推对照、Megatron-LM/torchtitan/AutoModel的golden与逐层dump、slime/vime/verl的分布式门禁、Axolotl/ms-swift/VeOmni/pith-train等的dtype与算子断言，最后收成一张调试接口表；
4. 给出一次可复现的对齐实验顺序、常见假阳性的指纹，以及本文的证据范围与源码基线。

## 一次对齐实验由六个量决定

"精度对齐"在工程讨论里常被压成一个标量：差多少、过不过。但只要读过几套框架测试，就会发现同一个"loss差1e-3"在不同语境下含义迥异：它可能是两个commit之间的bitwise回归，可能是FSDP与TP的拓扑对照，也可能是checkpoint恢复后第1步与连续训练第2步的轨迹差。**一次可复现的对齐实验至少要写清六个量：对照对象、两端分别是谁、度量口径、容差、环境，以及不合格时触发的动作。** 少写其中任何一个，阈值便失去可复现的意义。

Megatron-LM对`lm loss`的设计很能说明这一点：它同时维护两条检查，`DeterministicTest`要求`rtol=0, atol=0`，`ApproximateTest`默认相对误差`1e-5`（常规预训练用例设为5%），而GRPO训练循环脚本对`lm-loss`则采用1%相对容差。这三条并不矛盾，因为它们回答的是不同问题：第一条问"同一环境同一配置能否逐位复现"，第二条问"跨硬件或驱动后读数是否仍在同一量级"，第三条问"RL训练代码是否把loss算坏"。[`DeterministicTest`与`ApproximateTest`的定义](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/tests/functional_tests/python_test_utils/common.py#L46-L72)将这两类要求实现为两个独立类型而非单个可调阈值，这个设计本身就在提醒读者：容差不是一个数，而是你打算容忍哪一种误差。

本文采用三类明确的证据口径，各自支撑不同强度的结论：

| 口径 | 含义 | 在文中的位置 | 解读边界 |
| --- | --- | --- | --- |
| 源码推导 | 按固定commit核对入口、分支、阈值与断言 | 全文源码链接与代码块 | 证明"该commit下的实现逻辑如此"，不替代实际运行结果 |
| CPU合成算例 | 纯CPU脚本计算`dlogp`分布与理论容差上界 | 第1节层深上界、第2节`dlogp`分布 | 用于展示量级与分布形状，数值随真实模型分布变化 |
| GPU实测 | 真实GPU训练、算子benchmark、吞吐或收敛曲线 | 本文未执行 | 跨硬件数值与端到端训练收益须在目标GPU环境实测 |

以固定commit的源码为准尤为重要：例如AutoModel的`tests/ci_tests/golden_values/`下共有15个`.jsonl`，torchtitan的逐算子tracer位于`.claude/skills/numerics_debugging/scripts/`，按过时的文档路径检索容易扑空。因此正文涉及的文件路径、计数与阈值均直接核对自文末列出的15个固定commit。

### 六个层级：从单token概率到跨checkpoint轨迹

把训练系统里可供对照的观测量按"距参数更新远近"排列，可以归为六层。上层便宜、定位窄，下层昂贵、覆盖全，但定位会变粗。

| 层级 | 对照对象 | 典型度量 | 常见容差（示例） | 能抓到 | 容易漏 |
| --- | --- | --- | --- | --- | --- |
| 1. selected-token logprob | rollout的`old_logprobs`与训练端重算；或TP=1与TP=2的同一token | `dlogp`的mean/p95/p99/max；`ratio0`、`clipfrac0`、`approx_kl0` | 算子级fp32 `1e-5` / bf16 `1e-2`；WS2继承per-dtype表；Miles均值默认`1e-3`；AutoModel TP parity KL `2e-6` | kernel、serving路径、mask/tokenizer、权重同步；在optimizer更新前即可暴露 | 下游收敛与任务效果；均值会稀释稀疏尾部 |
| 2. loss | 同一batch的标量loss；或step序列 | 单步loss、逐step差值 | bitwise（torchtitan；Megatron `DeterministicTest`）；Miles snapshot `atol=2e-6`；verl SFT `1e-2`；AReaL SFT `rel=1.6e-2`；Megatron常规5%、GRPO 1% | 明显的计算错误、缩放错误、范围漂移 | 无法定位到具体层；聚合后可能掩盖正负抵消 |
| 3. grad norm | 不同并行拓扑/CP/DP的全局梯度范数；PP跨stage | `grad_norm`的绝对值或比值 | slime/vime `rel_tol=0.01, abs_tol=0.01`；Miles `0.03`；verl SFT `atol=1e-4, rtol=3e-2`；Megatron逐层Frobenius上界 | loss scaling、CP/DP归约、PP梯度累加、拓扑相关的梯度错 | 梯度方向错误、单层错误被其他层抵消；仅比较单一标量 |
| 4. parameter | 同一step后各拓扑/各rank的参数；或保存再加载后的参数 | 逐层SHA-256、逐张量`assert_close` | 多数为bitwise（`rtol=0, atol=0`）或逐层hash相等 | 权重同步、checkpoint保存/加载、初始化不一致 | 参数一致但optimizer state不一致；hash只校验字节不校验语义 |
| 5. optimizer state | Adam一阶/二阶矩、FP32 master weights、step计数 | 逐张量比较或hash；Adam `beta1=beta2=0`暴露原始梯度 | bitwise或与参数同级严格度 | 状态类型/精度错误、恢复时丢状态、梯度未正确写入 | 状态未写盘（仅打warning）时无从比较 |
| 6. checkpoint resume | 连续训练第`k+1..k+n`步与恢复后重放同一批数据 | 逐step loss envelope；恢复后的logits；RNG/optimizer/scheduler/data状态 | verl FSDP ckpt `atol=rtol=0`；AutoModel `standard`首步`1e-5+0.2%`、后续`5e-3+0.2%`；Megatron resume golden | RNG、数据顺序、scheduler、optimizer、权重格式的联合状态 | 两个分支同错但恰好一致；只测"能加载"不测轨迹 |

将五类漂移源、六层可观测对象与各自的定位盲区合到同一张图里，就能看清从"局部概率"到"完整轨迹"的传导链：

<div align="center">
  <img src="./pics/six-layer-precision-alignment.svg" alt="训练精度对齐的五类漂移源、六层可观测对象与定位开销权衡" width="100%">
</div>

**越往上越接近误差源头、越适合定位，越往下覆盖面越全、越适合兜底。** 排障时最常见的弯路是从最底层倒推：看到多步后loss曲线偏离就直接调整学习率或KL系数；但按RL-Kernel在WS2合约里确立的判定顺序，更新前的selected-token logprob尚未干净时，下游任何loss、reward或grad norm异常都不应先归为算法问题。**在一个尚未确认干净的观测面上调参，会把基础设施误差混作超参数噪声。**

### 容差从哪来：ULP、统计波动与工程门禁

容差表面上像经验值，实际来源可分为三类，读任何一个阈值前都应先辨明其归属。

**第一类来源是机器精度与算术语义，决定两个理论上等价的实现之间最小可分辨的差值。** fp32的机器epsilon是`1.192e-7`，bf16是`7.8125e-3`，两者相差近五个数量级，因此同一个`1e-5`在fp32上是84个epsilon、在bf16上连一个epsilon都不到。Miles的loss snapshot将`TENSOR_ATOL`定为`2e-6`，旁注给出实测依据：`torch.exp`的向量化实现在不同编译或CPU构建间可能相差1个ULP，团队在H200上测得`1.91e-6`，故以`2e-6`吸收该差异，其余算子仍要求bit-exact。这类容差用于验证"两个理论上等价的实现"，不适用于对比不同量化策略。

Megatron-LM的梯度比较把这类容差推进到理论分析层：它不按全局平均差划定阈值，而是依据浮点误差分析论文定理，按"层深+dtype"为每层参数计算Frobenius范数相对上界，形式为`k * C^(L+1-l) * eps_mch`，其中`l`是1-based层号、`L`是总层数、`k`吸收隐藏常数、`C`略大于1。在CPU上按`L=32, C=1.03, k=4`验算：bf16的允许上界从浅层`l=1`的`8.05e-2`收缩到深层`l=32`的`3.22e-2`，fp32则从`1.23e-6`收缩到`4.91e-7`。可见**越靠近输入、反向传播中误差累积越多的层，理应允许更宽的相对偏差**；若所有层共用同一个`1e-5`，既可能误杀浅层，也可能放过深层。

**第二类是训练语义与统计波动，决定跨硬件或换数据顺序后多大的偏差仍属正常。** 切换GPU型号、驱动或CUDA/cuDNN版本时，归约顺序与非确定性算子都会变化，多步训练的loss也会随数据顺序和随机性波动。Megatron-LM的常规预训练测试因此对`lm loss`同时保留Deterministic与Approximate（5%）双轨；GRPO循环测试将`lm-loss`设为1%相对容差（另加`1e-6`绝对项），`iteration-time`给15%、显存给10%，以吸收硬件差异同时拦截真实回归。[verl的SFT多后端比较](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/special_e2e/sft/compare_sft_engine_results.py#L31-L39)将loss设为`atol=1e-2, rtol=1e-2`、`grad_norm`设为`atol=1e-4, rtol=3e-2`，后者更宽是因为梯度范数经过通信、裁剪和累加，跨拓扑差异更难压进1%以内。

**第三类是工程门禁。** 这类阈值往往远宽于物理误差，作用在于判断是否需要暂停并转入底层排查。slime的`--ci-train-rollout-logprob-abs-diff-threshold`默认`0.1`，帮助文档说明`Defaults to 0.1; tighten it (e.g. 1e-6) for deterministic train/rollout alignment gates.`；vime将同一项硬编码为`<= 0.1`。slime与vime在step 0还要求`ppo_kl < 1e-8`、`kl_loss < 1e-8`，而Miles的[`check_kl`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/backends/training_utils/ci_utils.py#L12-L24)按模型类型分三支：dense模型最严，要求`abs(ppo_kl) < 1e-9`且`abs(pg_clipfrac) < 1e-10`；LoRA放宽到`abs(ppo_kl) < 1e-8`且`abs(pg_clipfrac) < 1e-10`；MLA分支则仅断言`ppo_kl < 1e-8`（未取`abs()`，也未检查`pg_clipfrac`），`kl_loss`统一要求`< 1e-9`。这些阈值检验的是"首步是否近似零更新"，而非"0.05的dlogp对RL收敛是否有害"。

WS2合约对容差的定位最为清晰：容差是**基础设施合约**，而非"算法无害"的证明；`max_abs_dlogp`过线代表两端数值对齐到可以继续排查算法问题的程度，而下游reward、KL、eval win rate等效应指标只用于评估严重性与排序，不能替代更新前的logprob合约（[`Tolerance Interpretation`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L142-L179)）。读任何阈值时都应先追问：它在证明实现等价还是控制训练风险，属于物理误差上界、统计波动容忍，还是"先别动算法"的工程开关。将容差显式写成"基础设施合约"，比单独记录一个数值更利于团队复用。

### 环境与口径：六个量里最容易被折叠的两个

容差之外，"环境"与"口径"常被折叠进配置文件，但它们对读数的影响往往超过阈值本身。环境不仅指GPU型号，还包括commit/镜像、CUDA/PyTorch/TransformerEngine/flash-attn版本、kernel与attention backend、dtype/量化策略、NCCL与collective设置、随机性与数据顺序、并行拓扑，以及输出目录与checkpoint来源。口径则是将观测压成标量的方式：mean还是max、active token还是全序列、per-sample还是per-token、pre-update还是post-update、比old logprob还是current logprob。

| 环境/口径项 | 为什么会改变读数 | 源码中的实例 |
| --- | --- | --- |
| 库版本与编译 | kernel选择、融合、epilogue、`exp`的SIMD/MKL实现都会变化 | Miles注释记录`torch.exp`跨构建1-ULP漂移（H200上测得`1.91e-6`）；torchtitan关闭FlexAttention的max-autotune以避免autotune选中不同kernel |
| attention/kernel backend | fused与unfused、FlashAttention版本、SDPA后端的归约顺序不同 | WS2将arithmetic schedule列在漂移源首位；Miles的true-on-policy要求两端使用同一attention backend；slime/vime的训推对齐同样逐算子对齐 |
| dtype与量化 | bf16/fp32、TF32、reduced-precision reduction、FP8/NF4的scale与反量化路径 | RL-Kernel按fp32/bf16分`1e-5`/`1e-2`；torchtitan的batch-invariant模式关闭TF32与reduced-precision reduction；WS2将量化单列一类 |
| collective与拓扑 | allreduce的算法/协议、TP/CP/FSDP分片边界、rank数 | torchtitan启用`NCCL_ALGO=allreduce:tree`、单channel、单线程；slime的CP scaling数学与grad norm矩阵；AutoModel的TP/CP parity |
| 随机性与数据 | seed、dropout、数据顺序、rollout采样 | Megatron测试要求关闭dropout；slime/vime使用固定rollout dump；AutoModel提供`StatefulRNG`/`ScopedRNG` |
| 输出与checkpoint来源 | 旧seed checkpoint、旧TensorBoard或`outputs`目录会污染对照 | torchtitan的[`loss_compare.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/scripts/loss_compare.py#L580-L584)显式`shutil.rmtree`清理旧TensorBoard目录，但未清理旧checkpoint目录；AutoModel的resume需同时校验状态与loss |
| 口径 | mean/max/p99、active token、per-sample/per-token、old/current logprob | 第2节的`2/256`（约0.8%）错位算例：mean `5.19e-3`、p99为0、max `1.06`；`train_rollout_logprob_abs_diff`的比较对象随`use_rollout_logprobs`切换 |

把环境与口径写进实验记录，至少要和loss一样显眼，否则同一句"精度对上了"在不同机器、不同tokenizer、不同聚合方式下说的可能是三件事。实验时只需保持上述环境不变，每次改动单个变量即可归因差值。

## step-0失配的读法：从selected-token logprob往上查

回到开篇的场景：step 0出现`train/train_rollout_logprob_abs_diff=0.12`、`ppo_kl=3e-4`。此时最先要按顺序排掉三个问题：**本次比较的逻辑输入是否相同、`dlogp`的分布形状是什么、哪一层开始偏离预期。**

WS2合约对"相同"的界定可直接照搬：same checkpoint and model version、same input token ids、same selected response/action token ids、same attention mask与action mask、same tokenizer version与tokenization policy、same padding语义、same pre-update state；若实现中存在position ids、cache-position metadata、sequence ids或packed-sequence metadata，也须一并纳入比较契约。逻辑输入未排干净时，比较**不是噪声大，而是无效**。大量看似"数值漂移"的现象，追根溯源其实是left/right padding不一致、mask维度错位、tokenizer版本不统一，或训练侧取错了old logprob来源。

### 先看分布形状，不只看均值

在CPU上用`[256, 4096]`的随机logits与同一组token id，只改变"另一端的计算方式"，即可得到四组形状截然不同的`dlogp`（脚本见[codes/dlogp_ledger.py](codes/dlogp_ledger.py)，均为纯CPU合成算例）：

| 对照组 | mean_abs | p95 | p99 | max_abs | max `ratio0` | `approx_kl0` | `clipfrac0` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fp32参考对比仅改logsumexp的fp32累加顺序 | 7.45e-7 | 1.91e-6 | 1.91e-6 | 2.86e-6 | 1.000 | 5.05e-13 | 0.000 |
| fp32参考对比logits先压到bf16再上转 | 2.59e-3 | 7.71e-3 | 1.45e-2 | 1.60e-2 | 1.015 | 6.86e-6 | 0.000 |
| fp32参考对比12/256（约4.7%）选中token错位 | 1.06e-1 | 0 | 3.36 | 5.32 | 85.6 | 4.55e-1 | 0.047 |
| fp32参考对比2/256（约0.8%）选中token错位 | 5.19e-3 | 0 | 0 | 1.06 | 2.89 | 3.39e-3 | 0.008 |

把这四类`dlogp`分布与第1节Megatron的逐层梯度理论相对上界并排对照，可以直观看出尾部稀释与层深放大两类数值效应：

<div align="center">
  <img src="./pics/dlogp-tail-and-bound.svg" alt="CPU合成算例四类dlogp分布的尾部稀释效应与Megatron逐层梯度相对上界对比" width="100%">
</div>

这四行数字比抽象论述更能说明"只看均值会漏掉什么"：

- 第一行是纯算术调度差，均值`7.45e-7`、max `2.86e-6`，`approx_kl0`仅有`5.05e-13`。这解释了为什么"KL几乎为零"无法反推"两端完全一致"：在该量级下，KL的二次项已经把差异平滑掉了。
- 第二行仅将logits转为bf16再上转，max `dlogp`就升至`1.60e-2`、`max ratio0=1.015`，但`clipfrac0`仍为0，因为距PPO的`[0.8, 1.2]`裁剪区间还很远。它说明**同一阈值在fp32与bf16下物理含义完全不同**，RL-Kernel的算子测试因此按dtype分设为`1e-2`（bf16/fp16）与`1e-5`（fp32），而非全局统一`1e-5`。
- 第三行错位`12/256`（约4.7%）的token，均值被拉到`0.106`，p95为0（`244/256=95.3%`位置完全相同），但p99跳到`3.36`、max `5.32`、`max ratio0`飙至85.6，`clipfrac0=4.7%`。只看均值时，0.106容易被误读为"略高于0.1"，实际却意味着近5%位置的policy ratio已失真85倍。
- 第四行仅错位`2/256`（约0.8%），均值`5.19e-3`、p99甚至为0，但max仍高达`1.06`、`max ratio0=2.89`、`clipfrac0=0.8%`。**不到1%的稀疏尾部错误即可同时绕过mean与p99；若门禁只卡均值或p99，这类逻辑错位会被直接放过。** 这正是WS2选择`max_abs_dlogp`而非均值或`approx_kl`作为primary failure signal的原因。

该算例使用随机logits，数值随真实模型的分布、temperature与序列长度变化，其作用在于区分四类误差源的分布形状。

### 从形状到怀疑对象

将上述四种分布形状与WS2的drift source taxonomy对应起来，可整理成一张排查路由表。WS2将漂移源分为四类：arithmetic schedule（不同kernel、融合、编译重写、attention实现、累加dtype）、reduction and collective（TP/FSDP/CP归约顺序、分片边界、非确定性collective）、quantization and dequantization（权重/激活/KV cache/scale/group size）、logical input and metadata（tokenizer、mask、padding、position、packed metadata）。下表结合了WS2的[`Decision Rule`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L275-L299)与各框架实留指标：

| 观测形状 | 优先怀疑 | 先查什么 |
| --- | --- | --- |
| 均匀小量：fp32约`1e-6`、bf16约`1e-3`，`approx_kl0`近0 | arithmetic schedule / reduction order | 固定同一份logits与token，切换attention backend、融合策略、`torch.compile`、累加dtype做单变量ablation（对应WS2的A1层） |
| 集中出现在对齐边界、特定序列长度或特定CP rank | mask / padding / position / CP切分 | 固定rollout dump，核对active token数、mask长度、position ids；确认rank间切片与`get_sum_of_sample_mean`分母 |
| 稀疏大值：少数位置`ratio0`远离1，`clipfrac0`为几个百分点 | tokenizer版本、token id错位、mask维度、权重同步版本 | dump最差位置的位置号、token id与两端logprob；先按logical input排除，再查weight checksum/version |
| 首步`ppo_kl`非零，同时`train_rollout_logprob_abs_diff`未打印或只打均值 | 指标口径：比较对象是`old_log_probs`还是`log_probs`、`use_rollout_logprobs`开关、聚合方式 | 回看loss函数里的指标构造，例如slime用`sum_of_sample_mean`对逐token绝对差聚合，且比较对象随`--use-rollout-logprobs`切换 |
| 仅部分rank漂移，其余rank正常 | distributed infrastructure：shard边界、collective算法、rank placement、local active token数 | 按rank打印`dlogp`与`active_count`；核对`NCCL_ALGO`、allreduce顺序、CP/EP分组（对应WS2的A2层） |
| 第1步正常，数步后loss/grad开始偏离 | optimizer state、权重同步反馈、FP8/TE、checkpoint恢复 | 比对每步参数hash、optimizer state、权重版本号；做resume对照；检查低精度路径的scale更新 |
| 多步后reward先涨后崩，而pre-update logprob干净 | 算法、reward、数据或KL约束问题 | 此时再进入算法侧排查；WS2的decision rule将该分支置于logprob干净之后 |

最后两行的顺序尤为关键：**"pre-update logprob干净"是进入算法排查的准入条件，而非算法无误的证明**；若logprob本身不干净，先调reward或KL系数只会掩盖基础设施误差。

### 一张跨框架能力矩阵

下面两张表把15个框架按"RL训推两端"与"预训练/微调"分开整理，因为两类系统的首要职责不同：前者天然要解释"rollout与train为何有差"，后者主要回答"同一训练在不同并行拓扑或精度配置下是否等价"。表内"基线核对与状态"列记录各框架固定commit下实际查验过的关键文件、阈值与启用状态，完整commit哈希列在文末。

**表A：RL训练-推理对齐的6家框架，按对照入口排列**

| 框架（基线） | 对照入口 | 门禁与容差 | 逐层/逐token证据 | 基线核对与状态 |
| --- | --- | --- | --- | --- |
| Miles（`3ccc2cb`） | `run_megatron`的`compare` / `run_and_compare`：SGLang comparator比激活，`logprob_comparator`比逐token logprob；`--ci-save/load-grad-norm`、`--ci-save/check-model-hash` | logprob默认`mean_abs_diff <= 1e-3`；loss snapshot `TENSOR_ATOL=2e-6`；grad norm比较`rel_tol=abs_tol=0.03`；step 0 `ppo_kl<1e-9`（dense）、`<1e-8`（LoRA/MLA） | 三阶段activation dump（`INFERENCE/FWD_ONLY/FWD_BWD`）；policy loss debug dump含train/old/rollout logprobs与finite位图；逐层SHA-256；权重/优化器checksum | `local_weight_checksum.py`承担本地checksum；`tests/e2e/precision/test_qwen3_0.6B_parallel_check.py`标记`disabled="Disabled due to bugs."`，`tests/e2e/fsdp/test_qwen3_0.6B_megatron_fsdp_align.py`未标disabled；`test_loss_snapshot.py`含12项`CONFIGS`；`logprob_comparator`在`common_keys`为空时静默返回`passed=True`；`ci_utils.py:16`的MLA分支未取`abs()`且未检`pg_clipfrac` |
| AReaL（`f289b98`） | SFT 16步golden（`fsdp-v1`/`megatron-v1`/`archon-v1`/`fsdp-v2`）；FP8逐层hook对比；无RL golden | SFT loss `rel=1.6e-2, abs=1e-5`；FP8按cosine `<0.95`标记可疑操作（日志而非assert） | FP8 `model_hooks`收集逐层激活/梯度 | 3份`ref_losses_*.json`均为16个值；`.github/workflows/nightly.yml`中的测试为`Dummy test (placeholder)` |
| verl（`10db40d`） | SFT golden（单卡为基线，比FSDP/FSDP2/Megatron）；PPO无golden；`full_determinism`；checkpoint bitwise | SFT loss `atol=rtol=1e-2`；`grad_norm` `atol=1e-4, rtol=3e-2`；FSDP ckpt `atol=rtol=0` | msprobe PrecisionDebugger仅支持Ascend；无通用activation dump | `test_sft_engine_all.sh`启用6组配置（FSDP x3、FSDP2 x1、Megatron x2），VeOmni（1处）、torchtitan（2处）与AutoModel（2处）共5段被注释；PPO的`check_results.py`未被工作流引用 |
| slime（`4c193f1`） | `train_rollout_logprob_abs_diff`门禁；`--ci-save/load-grad-norm`；5组并行配置`parallel_check`；loss CP不变性CPU测试 | logprob阈值默认`0.1`（可调低）；step 0 `ppo_kl<1e-8`、`kl_loss<1e-8`；grad norm `0.01`；`e2e-test-precision`由`run-ci-precision`标签触发 | 无逐层activation dump；无golden loss；CP loss scaling附数学推导注释与多进程测试 | 基线仅含`megatron_utils`与`sglang_utils`，无`fsdp_utils`与`metric_checker.py` |
| vime（`fa0b6e9`） | 与slime同源：logprob门禁、`--ci-save/load-grad-norm`；另有`--get-mismatch-metrics`与`examples/train_infer_mismatch_helper/mis.py` | logprob `<=0.1`硬编码；step 0 `ppo_kl<1e-8`；grad norm `0.01` | rollout data dump；无activation dump；checkpoint测试仅验证跑通 | `test_qwen3_4B_ckpt.py`只执行save/load，无loss或参数断言；routing replay场景豁免`kl_loss`首步检查 |
| RL-Kernel（`0965ef4`） | 算子级reference→native→fused；WS2合约将跨配置对照定义为`dlogp`（RFC文档） | 算子测试按dtype：fp32 `1e-5`、bf16/fp16 `1e-2`；GRPO loss设`1e-6/1e-4/1e-5`多档；WS2继承per-dtype表 | `summarize_kernel_drift`输出max/mean/active_count；无逐层activation dump | WS2仍是设计RFC，代码库无`PairedRunner`/`RuntimeTools`；`setup.py:148-150`通过`KERNEL_ALIGN_USE_FAST_MATH`开关控制`--use_fast_math` |

**表B：预训练、微调与通用训练的9家框架，按golden与逐层能力排列**

| 框架（基线） | golden / 回归 | 逐层/逐张量对照 | 并行或CP对齐 | 开关与缺口 |
| --- | --- | --- | --- | --- |
| Megatron-LM（`4fe0daf`） | 921个`golden_values_*.json`；常规测试`DeterministicTest` + 5% `ApproximateTest`；GRPO 1% loss | 激活/dgrad/wgrad/params五类dump；config logger；rerun state machine用于NaN/尖峰归因 | 逐层梯度Frobenius上界（按dtype/层深）；`batch_invariant_mode`内核；resume golden | rerun state machine源码标注为alpha实验特性 |
| torchtitan（`3c6932c`） | 15个golden `.txt`（6 `fake_pg` + 9 `real_pg`），文件头含`step loss grad_norm`；集成测试经`loss_compare --assert-equal`断言 | `activation_tracer.py`（DebugMode逐算子统计）+ `compare_numerics.py`（HTML diff），属独立工具脚本而非训练CLI | 集成测试覆盖并行组合；golden表头标注FSDP/TP/CP/EP（如`qwen3_a10g`为`FSDP=2, TP=2, CP=2, EP=8`） | 逐算子tracer位于`.claude/skills/numerics_debugging/scripts/`，主仓库代码未引用；`_read_golden_spec`读取表头除`step`外全部列，同时断言`loss`与`grad_norm` |
| AutoModel（`cdd19fc`） | 15个golden JSONL；checkpoint robustness 6阶段（Phase 0–5，默认0–4） | resume轨迹容差；TP/CP parity；example级activation compare | TP=1 vs TP=2 KL `2e-6`（baichuan `1e-4`）；CP output `1e-2`、input/param grad `5e-2`；resume首步`1e-5+0.2%`、后续`5e-3+0.2%` | `tests/ci_tests/golden_values/`下15个JSONL未被工作流或测试脚本引用；resume将精确状态门与loss envelope分离 |
| Axolotl（`c844099`） | 无golden；TensorBoard loss只检`final <= initial * 0.95`与范围 | `fp32_norms`在FSDP2下单独为norm模块启用fp32 `MixedPrecisionPolicy`；自定义Triton kernel有`assert_close` | 无deterministic模式；TP e2e测试被skip；SP有e2e | loss guard只判断"是否在下降"，不构成精度回归门禁 |
| LLaMA-Factory（`cabe59a`） | 无loss回归；无golden | 无tensor dump | v1含`full_determinism`；FP8跳过embed/lm_head/output/classifier与维度不整除16的层；MCA路径走`mcore_adapter` | MCA路径直接调用`mcore_adapter.models.AutoModel.from_pretrained`，未走自有`load_model`入口 |
| ms-swift（`637e8da`） | 无golden | HF↔Megatron权重转换后打印logit的mean/max diff，提示"小于0.1"但未做断言 | 无tensor dump；SP路径与非SP路径的loss实现不一致 | SP的`per_token_loss_func_sp`缺少非SP路径的`logits.float()`，是否损失精度取决于CE内部实现，需GPU实测确认 |
| VeOmni（`e25c72f`） | 无golden loss；无训练循环NaN guard | 无activation dump；bitwise logits parity测试覆盖HF与VeOmni多模型族 | FSDP2等价性仅断言`grad_norm`（loss仅打印不断言）；optimizer state round-trip bitwise；TF32默认关闭 | 无TP/PP；FP8仅用于推理；NPU设独立CI |
| pith-train（`f62378e`） | 无golden；DualPipeV vs reference loss `atol=rtol=1e-3`；FP8/grouped linear用`calc_diff < 1e-3` | 无通用dump；测试内做梯度cosine对比 | FSDP/EP/PP梯度与loss对比；[`distributed.py:71`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/distributed.py#L69-L73)显式开启TF32 | 并行测试分布在`test_dualpipev.py`、`test_muon_fsdp.py`等文件中，无独立`test_fsdp.py`；无GPU CI |
| Unsloth（`e1ae475`） | 无对齐/回归体系 | 无tensor dump | 单卡优先；分布式通信使用模型dtype，无FSDP精度测试 | 精度管理体现为逐算子dtype（softmax fp32、norm variance fp32、FP8/NF4 kernel的fp32累加）与量化守卫；仓库同时含AGPL-3.0 `COPYING`与Apache-2.0 `LICENSE`，正文仅链接转述 |

读这两张表，重点不在数"有/无"的个数，而在识别三个工程边界：

1. **"有工具"与"工具接入默认CI"是两回事。** slime的GPU precision测试由`run-ci-precision`标签触发，并非每个PR自动执行；RL-Kernel的主CI只跑dispatch与若干CPU-safe的attention测试，`test_op_accuracy`、`test_grpo_loss`不在其中，GPU测试位于需要`needs-gpu-ci`标签的`gpu-ci.yml`；AutoModel的15个golden JSONL未被工作流或测试脚本引用；torchtitan的逐算子tracer位于`.claude/skills/`目录，不是训练CLI的原生开关。这些差别决定了合入一次精度修复后，CI能否自动拦截下一次回归。
2. **同一个对象在不同框架里落在不同层。** slime/vime把核心精力放在`grad_norm`不随TP/PP/CP变化上，Megatron-LM与torchtitan聚焦于逐step loss与逐层张量，AutoModel聚焦于checkpoint全生命周期，RL-Kernel聚焦于单算子与`dlogp`合约，彼此服务于不同的工程痛点。
3. **某一层的缺失多数源于职责边界。** Axolotl、LLaMA-Factory、ms-swift以HuggingFace Trainer/Accelerate之上的微调封装为主，训练循环与AMP大量委托给上游，自身主要对loss、精度补丁与并行接线负责；Unsloth聚焦单卡kernel与量化。但只要框架对外宣称支持FSDP2、TP或CP路径，精度补丁在该路径上是否生效就是必须核验的问题，例如LLaMA-Factory的MCA路径直接通过`mcore_adapter`加载模型，绕开了自有的`load_model`入口，相关upcast补丁是否生效需要单独确认。

这两张矩阵最实用的读法，是顺着每一行定位"如果这一层出错，该查哪个文件、哪个flag、哪个测试"。

## 工程代码：六类机制留在哪里

矩阵说明了"哪家有"，真正复用还需看接口位置、默认动作与适用边界。下面挑选六类代表性机制走读固定commit源码，其余框架接口汇总在末尾的对照表中。

### 训推两端：Miles的均值门与RL-Kernel的合约

表A里最适合并排对照的是Miles与RL-Kernel：前者将工具落成可执行CLI，后者先把"什么算错"写成合约。两者对比恰好说明"对照口径"本身也是独立的工程产物。

Miles的`run_megatron`提供`compare`与`run_and_compare`两个入口，前者读取已有dump目录，后者依次跑baseline与target并自动比对。[`compare_impl`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/debug_utils/run_megatron/cli/commands/compare.py#L19-L40)先调用SGLang comparator比对激活（`--preset sglang_megatron`），再在两端均提供logprob目录时调用`compare_logprobs`，任一项失败即`sys.exit(1)`。逐token比较逻辑位于[`logprob_comparator.py`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/debug_utils/run_megatron/logprob_comparator.py#L135-L169)：

```python
    for key in common_keys:
        baseline = baseline_entries[key]
        target = target_entries[key]
        abs_diff = abs(baseline.logprob - target.logprob)
        diffs.append(abs_diff)
        baseline_logprobs.append(baseline.logprob)
        target_logprobs.append(target.logprob)

        if abs_diff > max_abs_diff:
            max_abs_diff = abs_diff
            max_diff_key = key

    sorted_diffs = sorted(diffs)
    num = len(sorted_diffs)

    baseline_worst = baseline_entries[max_diff_key]
    target_worst = target_entries[max_diff_key]

    return _CompareResult(
        passed=statistics.mean(diffs) <= threshold,
        num_positions=num,
        max_abs_diff=max_abs_diff,
        max_diff_position=max_diff_key[1],
        max_diff_baseline_logprob=baseline_worst.logprob,
        max_diff_target_logprob=target_worst.logprob,
        max_diff_token_id=baseline_worst.token_id,
        mean_abs_diff=statistics.mean(diffs),
        median_abs_diff=statistics.median(diffs),
        p95_abs_diff=sorted_diffs[int(num * 0.95)] if num > 0 else 0.0,
        p99_abs_diff=sorted_diffs[int(num * 0.99)] if num > 0 else 0.0,
        baseline_mean_logprob=statistics.mean(baseline_logprobs),
        target_mean_logprob=statistics.mean(target_logprobs),
        threshold=threshold,
        per_position_diffs=diffs,
    )
```

使用这套工具时有四个细节需要留意：

1. 它按`(batch_index, global_position)`合并各rank的JSON；[`_load_and_merge`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/debug_utils/run_megatron/logprob_comparator.py#L68-L98)注释说明TP rank因`runtime_gather_output=True`产生相同logprob故做去重，PP中间stage无logits不输出文件。该处理让工具可跨TP拓扑比较，但也意味着**TP内部各rank间的不一致不会在这里暴露**。
2. 它同时输出mean、median、p95、p99、max、最差位置与token id，诊断信息远比单一KL丰富；但`passed`的判据是`statistics.mean(diffs) <= threshold`，默认阈值`1e-3`作用在均值上。对照上一节算例，`2/256`（约0.8%）错位时mean为`5.19e-3`、p99为0、max达`1.06`，若错位比例进一步降低，均值可落入`1e-3`以内而max仍大幅越界。此外，当两端无公共键（`common_keys`为空）时，[`_compute_comparison`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/debug_utils/run_megatron/logprob_comparator.py#L107-L115)直接返回`passed=True`且`num_positions=0`，接入CI时须额外断言`num_positions > 0`。
3. 默认阈值`1e-3`写在函数签名中，CLI侧可通过`--logprob-threshold`覆盖；[CLI参数的help文本](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/debug_utils/run_megatron/cli/commands/args.py#L67)写的是`Logprob max abs diff threshold`，而实现中的`passed`采用均值。该工具在当前基线按固定阈值做均值判定，不按dtype分档，也不以max作为pass条件。
4. 该比较只覆盖前向logprob，不校验optimizer state或参数hash，状态层由同仓库的逐层hash与weight checksum工具承担。

除了逐token比较，Miles在三个位置埋下了可观测性接口：一是三阶段activation dumper，[`DumperPhase`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/utils/dumper_utils.py#L28-L31)定义`INFERENCE`、`FWD_ONLY`、`FWD_BWD`，由`--dumper-enable`控制，支持SGLang与Megatron两端在相同hook点落盘；二是训练时的policy loss现场，[`maybe_dump_policy_loss_debug`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/backends/training_utils/debug_dump.py#L13-L75)将每个样本的train/old/rollout logprobs、advantages、loss mask与`ppo_kl`/`pg_loss`的finite位图落盘以便事后回放；三是状态校验，[`compute_model_hashes_by_layer`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/backends/megatron_utils/ci_utils.py#L42-L59)按层做SHA-256，[`dump_local_weight_checksums`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/backends/megatron_utils/local_weight_checksum.py#L35-L81)将参数、buffer与optimizer state一并纳入checksum。true-on-policy模式则将跨仓库所需的内核策略收进同一对象：[`TrueOnPolicyKernelPolicy`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/miles/true_on_policy/config.py#L58-L108)同步派生SGLang参数、Megatron参数与三组环境变量（`NCCL_ALGO=Ring`、`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`），仅在`batch_invariant_mode`等开关启用时追加对应flag。这种"单一总开关派生两端参数"的做法能有效避免两端配置各写一半导致的漂移。

同时要注意测试的实际启用状态：[`tests/e2e/precision/test_qwen3_0.6B_parallel_check.py`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/tests/e2e/precision/test_qwen3_0.6B_parallel_check.py#L7-L14)注册CI时标有`disabled="Disabled due to bugs."`，而FSDP对齐测试位于[`tests/e2e/fsdp/test_qwen3_0.6B_megatron_fsdp_align.py`](https://github.com/radixark/miles/blob/3ccc2cb37eac2fc51844ac1b4cd4282e923708c1/tests/e2e/fsdp/test_qwen3_0.6B_megatron_fsdp_align.py#L7-L17)（不在`tests/e2e/precision/`目录下），在基线中未标disabled。评估框架的回归能力时，检查注册状态与检查脚本存在同等重要。

RL-Kernel走的是另一条路：先界定测量面，再推进实现。WS2合约将primary metric定义为`dlogp = train_recomputed_logp - rollout_old_logp`，只在active response/action token上计算，排除prompt、padding与被mask的位置，并要求训练侧用teacher forcing对既定序列打分而非重采样。合约逐项列出"逻辑输入一致"的判定清单，配套给出`ratio0 = exp(dlogp)`、`clipfrac0`、`approx_kl0`、`mean_abs_dlogp`、`p95/p99/max_abs_dlogp`等诊断量；[`Primary Failure Signal`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L94-L110)明确将reward、gradnorm、weightnorm、update norm归为下游症状，pass/fail从`dlogp`起算。代码侧目前已落地算子与参考实现，逐token drift汇总见[`summarize_kernel_drift`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/rl_engine/testing/reference_ops.py#L109-L142)：

```python
def summarize_kernel_drift(
    candidate: torch.Tensor,
    reference: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Summarize candidate-vs-reference drift for benchmark/test output."""

    if candidate.shape != reference.shape:
        raise ValueError(
            f"candidate shape {tuple(candidate.shape)} must match reference shape "
            f"{tuple(reference.shape)}"
        )

    diff = (candidate.float() - reference.float()).abs()
    if mask is not None:
        active = _bool_mask(mask, device=diff.device)
        active_diff = diff[active]
        active_count = int(active.sum().item())
    else:
        active_diff = diff.reshape(-1)
        active_count = int(diff.numel())

    if active_count == 0:
        max_abs = 0.0
        mean_abs = 0.0
    else:
        max_abs = float(active_diff.max().item())
        mean_abs = float(active_diff.mean().item())

    return {
        "max_abs_error": max_abs,
        "mean_abs_error": mean_abs,
        "active_count": active_count,
    }
```

三十余行代码体现了WS2的三条核心约定：先将candidate与reference统一上转fp32再做差；仅统计`mask`为真的active token并返回`active_count`，避免padding位置稀释均值；同时输出`max`与`mean`。对应到算子测试，[`test_accuracy`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/tests/test_op_accuracy.py#L143-L187)采用`1e-2`（bf16/fp16）与`1e-5`（fp32）两档阈值，GRPO loss的native vs Triton对比处于`1e-4`量级；这些是同一算子不同实现间的容差，不能直接套用作训推两端的阈值。

WS2的[`Drift Source Taxonomy`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L181-L274)与[`Layered Ablation Strategy`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L301-L330)是最可直接复用的方法论：在A0（全对齐参考）之上，每次只放开一类漂移源，依次做A1算术调度、A2归约拓扑、A3量化与A4两两组合。**当所有差异同时打开时，观测只能告诉你"不相等"，无法指向具体成因**；A0到A4的阶梯则把"等价验证"拆成可归因的单轴消融。

WS2在当前基线仍是RFC：合约[`Scope`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/docs/design/ws2_cross_config_logprob_drift_contract.md#L47-L62)写明不包含多卡测试基础设施、运行时门禁与自动逐层探针，代码库中也不存在`PairedRunner`或`RuntimeTools`，落地时须将其口径接入自有训练运行时。另外，[`setup.py`](https://github.com/RL-Align/RL-Kernel/blob/0965ef488eaf7fce78f97be70c52d95de4895dcb/setup.py#L148-L150)已通过`KERNEL_ALIGN_USE_FAST_MATH`环境变量控制`--use_fast_math`，而非默认开启。将taxonomy、ablation与decision rule连起来看，Miles的CLI适合作为排查入口，WS2适合作为设计门禁前的口径模板，两者结合比单独追一个阈值更有操作性。

### golden与逐层对照：Megatron-LM、torchtitan、AutoModel

Miles与RL-Kernel回答"两端是否一致"，要进一步追查"从哪一层开始不一致"，则需要golden曲线与逐层张量。下面三家分别代表三种工程落点：Megatron-LM把逐层dump做成训练参数，torchtitan把逐step loss做成可断言脚本，AutoModel把checkpoint生命周期做成六阶段测试。

先看Megatron-LM的golden体系：由`golden_values_*.json`（存逐step指标）、`get_test_results_from_tensorboard_logs.py`（从TensorBoard抽取标量）与`common.py`中的`read_golden_values_from_json`/`pipeline`组成。基线`4fe0daffe4fc45efc231efc7b5bfc3018d81d516`下共有921个`golden_values_*.json`，覆盖`lm loss`、`num-zeros`、`iteration-time`、显存、`generated_tokens`、`logprobs`等指标。常规预训练测试对`lm loss`同时挂接`DeterministicTest`（`rtol=0, atol=0`）与`ApproximateTest(atol=0, rtol=0.05)`，GRPO循环测试则用1%的loss容差，并将iteration-time与显存分别放宽到15%和10%，直观展示了"同一指标按场景分设容差"。

逐层dump的入口位于`TrainingConfig`的五个interval字段（[`save_params_interval`等](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/megatron/training/config/training_config.py#L401-L413)），实现侧依赖两种hook：前向由[`ActivationLogger`](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/megatron/training/activation_logging.py#L88-L110)为`LINEAR_TYPES`（含`nn.Linear`、`nn.Embedding`、TP的Column/RowParallelLinear、TE变体与Router）注册`forward_hook`，反向由[`DataGradLogger`](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/megatron/training/dgrad_logging.py#L63-L95)注册`full_backward_hook`，wgrad与参数则由训练循环按interval落盘。这套机制适合自研框架"以Megatron为基准"逐层对齐，代价是落盘路径与TP/PP/EP rank强绑定，离线比对`.pth`时需自行建立模块名映射。

最体现"容差由层深与dtype推导"的是梯度比较。[`check_gradient`](https://github.com/NVIDIA/Megatron-LM/blob/4fe0daffe4fc45efc231efc7b5bfc3018d81d516/tests/functional_tests/python_test_utils/test_optimizer_grads_match.py#L80-L101)先算相对Frobenius差，再调用`expected_rel_bound`按层号和dtype给出理论允许上界：

```python
def check_gradient(
    g_hat: TensorLike,
    g_ref: TensorLike,
    l: int,
    *,
    L: int = 32,
    C: float = 1.03,
    dtype: Optional[torch.dtype] = None,
    k: float = 4.0,
) -> Tuple[float, float, bool]:
    """
    Compute (rel_error, bound, ok) for layer l.
    - If dtype is None, infer from g_ref (or g_hat if needed).
    # See https://www.arxiv.org/pdf/2506.09280 theorem 5.3
    """
    # Infer dtype if not provided
    if dtype is None:
        t0 = next(iter(_as_iter(g_ref)))
        dtype = t0.dtype
    rel = relative_grad_diff(g_hat, g_ref)
    bnd = expected_rel_bound(l, L=L, C=C, dtype=dtype, k=k)
    return rel, bnd, (rel <= bnd)
```

其中`l`为1-based层号，`expected_rel_bound`以`depth = max(L + 1 - l, 0)`计算距输出端的深度，再乘`C^depth * eps_mch * k`；对FP8特意取bf16的`eps_mch`（对应论文假设）。回到第2节图示中的CPU算例：`L=32, C=1.03, k=4`时，bf16的浅层上界为`8.05e-2`、深层为`3.22e-2`，fp32则收紧到`1e-6`量级。**容差由dtype的epsilon、层深与隐藏常数k共同决定，而非凭经验拍定。** 工程上还有两项前提：直接比`exp_avg`会混入Adam动量，因此对应测试要求将`adam-beta1`与`adam-beta2`置零，使一阶矩直接暴露上一步原始梯度；同时README提醒脚本对row-parallel层的切分逻辑针对GPT结构编写，切换模型族需改写映射，且依赖旧优化器checkpoint格式。

Megatron-LM另有一项常与精度对齐混谈的工具：rerun state machine。它通过`DISABLED`、`VALIDATE_RESULTS`、`REPORT_DETERMINISM_STATS`三种模式重放迭代，将异常区分为`CORRECT_RESULT`、`TRANSIENT_ERROR`（同GPU不复现）与`PERSISTENT_ERROR`（同GPU复现、换GPU不复现），用于NaN与尖峰loss的故障分诊。源码开头标明其为alpha实验特性、尚未大规模验证，因此定位是"疑似硬件/SDC时的分诊工具"，而非精度门禁。`batch_invariant_mode`及其Triton覆写定位类似：将`mm`、`addmm`、`_log_softmax`、`mean.dim`替换为与batch组成无关的实现，为RL的decode/train一致打底。

torchtitan的落点高度集中：`loss_compare.py`配合一组golden文件。脚本支持比较两个commit或两个配置，默认启用deterministic与seed checkpoint，`--assert-equal`通过`unittest`对每一步标量做**精确相等**断言（[`scripts/loss_compare.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/scripts/loss_compare.py#L9-L20)）。集成测试中，[`run_tests.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/tests/integration_tests/run_tests.py#L137-L151)的`_read_golden_spec`从golden表头读取最大步数以及除`step`外的全部列名，把`--metrics`、`--import-result`与`--assert-equal`传给`loss_compare`。基线`tests/assets/losses/`下共有15个文件（6个`fake_pg`、9个`real_pg`），文件头直接标注并行配置，例如[`real_pg/qwen3_a10g.txt`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/tests/assets/losses/real_pg/qwen3_a10g.txt#L1-L4)为`FSDP=2, TP=2, CP=2, EP=8`，列为`step loss grad_norm`，因此基线会将`loss`与`grad_norm`一并纳入断言。

torchtitan的逐算子排查脚本位于`.claude/skills/numerics_debugging/scripts/`：`activation_tracer.py`基于`torch.utils._debug_mode.DebugMode`，按op记录模块FQN、源码位置、forward/backward阶段、shape、dtype、L2 norm、min/max/mean及输入输出的norm-hash，用于捕捉in-place mutation与逐位分歧（[`activation_tracer.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/.claude/skills/numerics_debugging/scripts/activation_tracer.py#L7-L37)）；`compare_numerics.py`将两份日志对齐并生成交互式HTML diff，按手动override、精确key、模糊key、数值统计四步匹配（[`compare_numerics.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/.claude/skills/numerics_debugging/scripts/compare_numerics.py#L8-L35)）。即便`torch.compile`/FSDP/AC改写了模块名，这套脚本仍能借助统计量对齐；但它属于独立工具脚本，既非`Trainer`原生flag，也未接入主CI。

torchtitan还将determinism与batch invariance拆为两套开关。[`set_determinism`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/utils.py#L114-L152)开启`torch.use_deterministic_algorithms`、cuDNN deterministic与`CUBLAS_WORKSPACE_CONFIG=:4096:8`，按`distinct_seed_mesh_dims`为PP等轴分配独立seed，并特意关闭`fill_uninitialized_memory`以防与DeepEP通信流竞争；[`set_batch_invariance`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/torchtitan/distributed/utils.py#L283-L352)则进一步将`mm/addmm/_log_softmax/mean.dim`替换为`batch_invariant_ops`的Triton实现，设置一组NCCL环境变量（`NCCL_LAUNCH_MODE=GROUP`、关闭SHARP/NVLS/P2P、单channel、`allreduce:tree`、单线程），同时关闭reduced-precision reduction与TF32。前者保证"同一批数据重跑一致"，后者保证"同一token在不同batch组成下输出相同logprob"；对RL而言，后者才是小batch decode与大batch prefill对齐概率的前提，且源码注释要求调用方同时开启`debug.deterministic`。

AutoModel把重心放在checkpoint生命周期：`test_checkpoint_robustness_llm.py`在隔离进程中运行Phase 0–5，依次覆盖source parity、训练并保存、AutoModel重载、vanilla-HF重载、native resume与可选cross-TP重载；Phase 0–4默认启用，Phase 5由`cross_tp_size`开启（[阶段定义](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/ci_tests/README.md#L82-L95)）。resume容差采用两段式envelope：

```python
_RESUME_LOSS_TOLERANCE_PROFILES = {
    "strict": _ResumeLossTolerance(
        profile="strict",
        first_step_atol=1e-6,
        first_step_rtol=0.0,
        later_step_atol=1e-6,
        later_step_rtol=0.0,
    ),
    "standard": _ResumeLossTolerance(
        profile="standard",
        first_step_atol=1e-5,
        first_step_rtol=2e-3,
        later_step_atol=5e-3,
        later_step_rtol=2e-3,
    ),
    "relaxed": _ResumeLossTolerance(
        profile="relaxed",
        first_step_atol=1e-4,
        first_step_rtol=7.5e-3,
        later_step_atol=1e-2,
        later_step_rtol=7.5e-3,
    ),
}
```

[`resume_trajectory.py`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/functional_tests/checkpoint_robustness/resume_trajectory.py#L73-L95)的三档配置分别约束共享轨迹的两个阶段：恢复后首步更紧（`standard`为`1e-5 + 0.2%`），后续步放宽至`5e-3 + 0.2%`，有效容差按`atol + rtol * max(abs(uninterrupted_loss), abs(resumed_loss))`计算。Phase 4要求在首条共享step完成相同FSDP unshard/reshard生命周期后、optimizer更新前，rank-local模型参数与optimizer张量精确一致，loss envelope是这道精确状态门之后的第二道oracle。**恢复失败最常见的原因是optimizer、scheduler、RNG或data状态中某一项未正确恢复；只比loss往往要到多步之后才暴露，甚至被envelope吸收。** 因此精确状态门与loss envelope必须分设。AutoModel的TP parity默认以KL `2e-6`为阈值（baichuan族为`1e-4`，[`run_tp_output_parity_minified.py`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/functional_tests/llm_pretrain_and_kd/run_tp_output_parity_minified.py#L493-L499)），CP parity对output用`1e-2`、对input/param grad用`5e-2`（[`run_attention_cp.py`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/functional_tests/context_parallel/run_attention_cp.py#L465-L473)），前者检逐token概率等价，后者检attention数值容差。基线`tests/ci_tests/golden_values/`下的15个JSONL未被工作流或`tests/ci_tests`脚本引用，目前仅作静态参考文件存放。

### 分布式一致性：CP不变性与grad norm门禁

golden与逐层dump适合定位单次运行，而并行拓扑本身就会改变浮点归约顺序，此时需要一个**不随拓扑变化**的标量作为锚点，最常见的是`grad_norm`。slime与vime的CP不变性体系最为完整。

slime的[`loss_function`](https://github.com/THUDM/slime/blob/4c193f1f37509cca70f0e88807a9305b70f63f4e/slime/backends/megatron_utils/loss.py#L1343-L1360)在返回Megatron前做两件事：为不含loss token的CP rank补上`0 * logits.sum()`避免allgather-CP反向reduce-scatter死锁，并按microbatch/global batch/DP+CP规模做显式缩放：

```python
    # With allgather-CP, some CP ranks may have no loss-contributing tokens (e.g., all
    # padding). Without this, gradient doesn't flow through their attention path, so
    # the CP gather's backward (reduce-scatter) is not called, deadlocking other CP
    # ranks that call it. Adding this zero loss forces autograd to traverse the full
    # graph on every rank without changing gradient values.
    if args.allgather_cp and mpu.get_context_parallel_world_size() > 1:
        loss = loss + 0 * logits.sum()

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

这段缩放与Megatron的两次除法及DDP归约平均构成恒等式。[`test_loss_cp_invariance.py`](https://github.com/THUDM/slime/blob/4c193f1f37509cca70f0e88807a9305b70f63f4e/tests/test_loss_cp_invariance.py#L1-L53)注释拆解了四步：loss预乘`num_microbatches / step_global_batch_size * (dp*cp)`，Megatron除以`num_microbatches`，DDP再除以`dp*cp`，最终得到不含`cp`的`final_grad = total_sum_of_rollout_means / step_global_batch_size`。代入具体数值验算：设`num_microbatches=4`、`step_global_batch_size=16`、`dp*cp=8`，预乘因子为`4/16*8=2`；经Megatron除以4、DDP除以8后，总系数为`2 * 1/4 * 1/8 = 1/16`，恰好等于`1/step_global_batch_size`。这一推导说明为何`grad_norm`在不同`(dp, cp)`分解下保持不变，也解释了为何per-token loss路径要乘以`cp_size`来抵消Megatron内部的除法。**单看`loss.py`里的乘法像是私有约定（甚至第1351行注释还误写成了"divide by cp_size"，实际第1360行乘以`cp_size`以抵消Megatron的除法），合起来看则是三层缩放抵消的结果，少一层就会显式多出一个因子。**

slime的门禁分三层：首层在[`model.py`](https://github.com/THUDM/slime/blob/4c193f1f37509cca70f0e88807a9305b70f63f4e/slime/backends/megatron_utils/model.py#L900-L939)的`--ci-test`下要求`train/train_rollout_logprob_abs_diff <= threshold`、`step 0 ppo_kl < 1e-8`、`kl_loss < 1e-8`（routing replay豁免后者）；第二层用`--ci-save-grad-norm`/`--ci-load-grad-norm`以`rel_tol=0.01, abs_tol=0.01`比对；第三层在GPU上运行[`parallel_check`](https://github.com/THUDM/slime/blob/4c193f1f37509cca70f0e88807a9305b70f63f4e/tests/test_qwen3_0.6B_parallel_check.py#L12-L21)，覆盖`(2,1,1,1)`、`(8,2,2,2)`、`(8,4,1,1)`、`(8,1,4,1)`、`(8,1,1,4)`五组`(gpus, tp, pp, cp)`配置，先在`calculate_per_token_loss`两种模式下保存grad norm，再逐配置加载校验。对应指标`train_rollout_logprob_abs_diff`定义在[`loss.py`](https://github.com/THUDM/slime/blob/4c193f1f37509cca70f0e88807a9305b70f63f4e/slime/backends/megatron_utils/loss.py#L1135-L1150)：对`(log_probs_to_compare - rollout_log_probs).abs()`逐token取绝对差后用`sum_of_sample_mean`聚合，比较对象随`use_rollout_logprobs`开关切换。查看该指标前，**须先核对它比较的是重算的old logprob还是当前策略logprob，以及聚合方式是per-rollout平均还是per-token平均**。

vime与slime同源：首步logprob差值硬编码为`<= 0.1`，`ppo_kl < 1e-8`、`kl_loss < 1e-8`（routing replay豁免），`grad_norm`容差`rel_tol=0.01, abs_tol=0.01`（[`model.py`](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/backends/megatron_utils/model.py#L801-L839)）。其扩展能力面向train-infer mismatch的度量与修正：[`--get-mismatch-metrics`](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/vime/utils/arguments.py#L1697-L1705)配合`--custom-tis-function-path`使用，`mis.py`提供`compute_mis_weights`与`calculate_veto_mask`等纯函数，用于将分布差异显式量化并做重要性加权修正，而非追求bitwise等价。checkpoint测试[`test_qwen3_4B_ckpt.py`](https://github.com/vllm-project/vime/blob/fa0b6e909bfb578d72afc58011348ed902daf2e4/tests/test_qwen3_4B_ckpt.py#L147-L156)仅执行save/load流程，未包含loss或参数数值断言。

verl的SFT golden采用"多后端对单卡golden"模式：[`test_sft_engine_all.sh`](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/special_e2e/sft/test_sft_engine_all.sh#L10-L58)在基线`10db40d`下启用了6组配置（单卡FSDP golden、FSDP1 `sp2`、FSDP1 `no_rmpad`、FSDP2 `sp2`、Megatron `tp2/pp2/vpp2/cp2`、Megatron Ray模式），VeOmni（1处）、torchtitan（2处）与AutoModel（2处）共5段配置均被注释，最后由`compare_sft_engine_results.py`对`train/loss`与`train/grad_norm`执行`assert_close`。另一处值得借鉴的设计是[`enable_full_determinism`](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/verl/workers/engine/utils.py#L31-L63)：除常规`PYTHONHASHSEED`、`CUBLAS_WORKSPACE_CONFIG`、`FLASH_ATTENTION_DETERMINISTIC`、`NCCL_DETERMINISTIC`、`NCCL_ALGO=Ring`、`NCCL_PROTO=Simple`外，额外默认设置`VERL_DISABLE_FLASH_ATTN_CE=1`；注释解释flash-attn的Triton cross-entropy归约不具备确定性，`FLASH_ATTENTION_DETERMINISTIC`仅覆盖attention反向，`use_deterministic_algorithms`也管不到自定义Triton算子，故强制回退到纯PyTorch的`log_softmax+gather`。这说明确定性不能只靠单个总开关，必须逐一排除非确定性自定义算子。对应的FSDP checkpoint回环测试在`FLASH_ATTENTION_DETERMINISTIC=1`下要求重载前后logits满足`atol=rtol=0`（[`test_fsdp_ckpt.py`](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/special_distributed/test_fsdp_ckpt.py#L133-L153)）。PPO侧的[`check_results.py`](https://github.com/volcengine/verl/blob/10db40d0da4d59150bb389960b77585f81a89b8d/tests/special_e2e/check_results.py)未被CI工作流调用，PPO路径尚无golden门禁。

AReaL体现了"有golden""有FP8对比""有nightly"三者完成度的分化：[`tests/sft/test_sft.py`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/tests/sft/test_sft.py#L15-L29)基于3份16步`ref_losses_*.json`参数化测试`fsdp-v1`/`megatron-v1`/`archon-v1`/`fsdp-v2`，[容差](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/tests/sft/test_sft.py#L80-L90)设为`rel=1.6e-2, abs=1e-5`；Megatron确定性开关收拢在[`set_deterministic_algorithms`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/areal/engine/megatron_utils/deterministic.py#L13-L60)；FP8逐层比对用[`find_problematic_operations`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/tests/fp8/comparison_utils.py#L249-L267)的cosine `0.95`阈值标记异常；而nightly工作流在基线仍为[`Dummy test (placeholder)`](https://github.com/inclusionAI/AReaL/blob/f289b989bc5d1930d5c6d592d335e2ffaf8c2f01/.github/workflows/nightly.yml#L149-L154)。

### dtype与算子断言：从fp32_norms到SP路径的缺口

当golden与grad norm均未报警、但特定并行配置下loss仍出现小量偏移时，根因往往落在dtype策略或单个算子上。这类检查通常在已知高风险点布置断言。

Axolotl的`fp32_norms`是选择性精度策略的典型实现。FSDP2的`MixedPrecisionPolicy`常将参数降至bf16前向计算，而RMSNorm/LayerNorm的归约在bf16下容易累积舍入误差，Axolotl因此允许为norm模块单独包裹fp32 policy。[`shard_norms_fp32`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/fp32_norms.py#L67-L126)的实现如下：

```python
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    outer_policy = (fully_shard_kwargs or {}).get("mp_policy")
    output_dtype = getattr(outer_policy, "param_dtype", None)
    fp32_policy = MixedPrecisionPolicy(
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
        output_dtype=output_dtype,
    )

    matches = [
        (name, module)
        for name, module in model.named_modules()
        if _matches_norm_class(module, patterns)
    ]

    if not matches:
        LOG.warning(
            "fp32_norms enabled but no modules matched patterns %s. Check "
            "fp32_norm_classes against the model's actual norm class names.",
            patterns,
        )
        return 0

    shard_kwargs = dict(fully_shard_kwargs or {})
    shard_kwargs["mp_policy"] = fp32_policy

    for _name, module in matches:
        for param in module.parameters(recurse=False):
            param.data = param.data.to(torch.float32)
        for buffer in module.buffers(recurse=False):
            if buffer.dtype.is_floating_point:
                buffer.data = buffer.data.to(torch.float32)
        fully_shard(module, **shard_kwargs)
```

这段实现的关键在三处：以外层policy的`param_dtype`作为`output_dtype`，确保norm输出仍转回bf16；逐个将匹配到的norm模块参数与浮点buffer转为fp32后再`fully_shard`，否则policy只改计算不改存储dtype；若未匹配到任何模块，仅记录warning并返回0，这种"配置看似开启却未命中模块"的情况极难从loss直接察觉。函数入口同时拒绝FSDP1（`fsdp_version != 2`直接抛`ValueError`），因为FSDP1在wrap group内强制统一flat-param dtype。**选择性精度在FSDP2中可行的前提，是存储dtype、计算policy与分片边界三者同时对齐。**

Axolotl其余测试偏重训练守护：`tests/test_triton_kernels.py`将自定义kernel与PyTorch参考做`assert_close`，多数kernel用`1e-4`，bf16的entropy/selective log_softmax放宽至`5e-2`或`0.1`；`check_tensorboard_loss_decreased`仅检验`final <= initial * 0.95`与数值区间，属于确认"模型在学习"的smoke check；未提供`torch.use_deterministic_algorithms`，TP e2e测试处于skip状态。做resume对齐前，也应先确认optimizer state确实写入checkpoint且未降级为warning，否则状态对比无从谈起。

ms-swift的差异体现在两条loss路径上：HF Trainer路径的[`per_token_loss_func`](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/utils.py#L99-L114)先执行`logits = logits.float()`再调用`F.cross_entropy`；SP路径的[`per_token_loss_func_sp`](https://github.com/modelscope/ms-swift/blob/637e8daff7fa787fed005c00e3bd8446758eea77/swift/trainers/utils.py#L67-L96)则直接将logits传入`ChunkedCrossEntropyLoss`或`CrossEntropyLoss`，未做显式fp32上转。**这是一处明确的实现不一致；SP路径是否损失精度，取决于所选`ChunkedCrossEntropyLoss`或`CrossEntropyLoss`是否在内部执行fp32上转，需要GPU实测确认。** 其HF↔Megatron权重转换测试则只打印logit的mean/max diff并提示"mean_diff (with loss) less than 0.1"，未设自动断言，属于人工核查而非阻断门禁。

VeOmni将算子级验证做成多模型族bitwise测试：`tests/models/test_models_logits_equal_v5.py`覆盖Causal-LM、VLM、MoE/MLA，明确标注可达到bitwise的配置以及因MLA SDPA或`causal_conv1d`实现差异而无法bitwise的边界；[`enable_high_precision_for_bf16`](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/utils/helper.py#L394-L431)全局关闭TF32与bf16 reduced-precision reduction，`enable_full_determinism`补齐NCCL、FlashAttention与cuDNN开关。其FSDP2等价性测试将主断言放在`grad_norm`上（`keys=["grad_norm"]`），loss只打印不断言，因为rank 0的loss仅为本地分片部分和；**在FSDP下，全局loss本身需要额外归约加权，直接比对rank 0日志会把归约口径差异误判为数值错误。**

pith-train的断言集中在算子与流水线调度：`test_deepgemm_fp8_linear_correctness.py`以`calc_diff < 1e-3`检验FP8与BF16的输出、输入梯度与权重梯度，`test_dualpipev.py`对DualPipeV与reference的loss采用`atol=rtol=1e-3`，`test_grouped_linear_correctness.py`采用`rtol=1e-5, atol=1e-6`。它没有golden与通用dump，且在[`setup_torch_runtime`](https://github.com/mlc-ai/pith-train/blob/f62378ea3d9fab4533b90a2a3dfbe65e77495e08/pithtrain/modules/distributed.py#L69-L73)中显式启用`torch.backends.cuda.matmul.allow_tf32 = True`与`torch.set_float32_matmul_precision("high")`，跨硬件比对前必须先对齐TF32环境。

LLaMA-Factory的亮点在于v1的[`enable_full_determinism`](https://github.com/hiyouga/LlamaFactory/blob/cabe59a343c89e343dd731798ea21f6fdf9989ca/src/llamafactory/v1/utils/helper.py#L29-L55)与FP8层过滤（[`module_filter_func`](https://github.com/hiyouga/LlamaFactory/blob/cabe59a343c89e343dd731798ea21f6fdf9989ca/src/llamafactory/train/fp8_utils.py#L70-L93)跳过embedding/lm_head/output/classifier及维度不能整除16的层）。由于常规训练路径大量委托给HF Trainer，而MCA路径直接通过[`mcore_adapter.models.AutoModel.from_pretrained`](https://github.com/hiyouga/LlamaFactory/blob/cabe59a343c89e343dd731798ea21f6fdf9989ca/src/llamafactory/train/mca/workflow.py#L180)加载模型、未走自有`load_model`入口，排查时应优先核对同一模型走不同后端路径时精度补丁是否均已生效。

Unsloth以单卡kernel与量化为核心，未构建跨拓扑对齐或回归体系：其精度管理体现在逐算子dtype控制（softmax固定fp32、norm variance在fp32中计算、FP8/NF4 kernel采用fp32累加，无fp32 master weights，loss scaling委托HF Trainer）。例如[`act_quant_kernel`](https://github.com/unslothai/unsloth/blob/e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e/unsloth/kernels/fp8.py#L124-L137)对全零行将scale设为`1.0`以防LoRA零梯度引发除零NaN，这是典型的kernel级数值守卫。该仓库同时包含AGPL-3.0的`COPYING`与Apache-2.0的`LICENSE`，本文仅链接转述其行为，不复制源码。

### 调试接口与熔断开关一张表

将分散在各框架的flag、脚本与断言按"是否阻断训练"分为三类：**仅记日志**、**跳步/降级**与**断言/退出/重跑**。前两类常见于大规模训练日志，但只有第三类能在无人值守时拦截回归；不少框架的precision gate仅在`--ci-test`或特定PR标签下激活，容易让人误将"有指标"当成"有门禁"。

| 类别 | 接口/参数（示例） | 触发动作 | 边界与备注 |
| --- | --- | --- | --- |
| 确定性 | `debug.deterministic`（torchtitan）、`full_determinism`（verl/VeOmni/LLaMA-Factory v1）、`use_deterministic_algorithms`（AReaL/slime/vime）、`--deterministic-mode`、`--true-on-policy-mode`（Miles） | 初始化时修改全局算法/cuDNN/cuBLAS/NCCL/TE行为 | 覆盖范围因框架而异；`VERL_DISABLE_FLASH_ATTN_CE=1`说明开启deterministic不自动覆盖所有自定义kernel；通常伴随吞吐下降 |
| batch-invariance | `debug.batch_invariant`（torchtitan）、`batch_invariant_mode`（Megatron）、`set_batch_invariant_mode`（VeOmni）；Miles true-on-policy生成`--batch-invariant-mode` | 以固定归约顺序的Triton kernel覆写`mm`/`addmm`/`log_softmax`/`mean`，关闭reduced-precision reduction、TF32与非确定collective | 直接服务RL的decode/train一致；torchtitan注释要求同步开启deterministic；不保证覆盖全部attention或融合算子 |
| golden / 回归 | `golden_values_*.json`（Megatron）、`loss_compare --assert-equal`（torchtitan）、`golden.jsonl` + `compare_sft_engine_results.py`（verl SFT）、`ref_losses_*.json`（AReaL SFT）、`TENSOR_ATOL` snapshot（Miles） | 断言/退出；或仅记录 | 对象多为loss（部分含`grad_norm`），不定位到层；torchtitan要求bitwise，verl/AReaL用相对容差；AutoModel的15个JSONL未接入自动断言 |
| 逐层/逐token dump | `--save-{activations,dgrads,wgrads,params}-interval`（Megatron）、`--dumper-enable` + policy loss dump（Miles）、`activation_tracer.py`（torchtitan）、`summarize_kernel_drift`（RL-Kernel） | 落盘/统计，不阻塞训练 | 需额外存储与离线比对；模块名与并行拓扑强绑定；RL-Kernel的`dlogp`汇总目前止于算子级，WS2运行时未落地 |
| 并行不变性 | `--ci-save-grad-norm` / `--ci-load-grad-norm`（slime/vime/Miles）、`parallel_check`（slime、Miles中已disabled的一套）、TP/CP parity（AutoModel）、FSDP equivalence（VeOmni）、SP/TP测试（verl） | 断言梯度范数/相对差/逐张量`assert_close` | 仅覆盖测试列举的拓扑；`grad_norm`为标量可能掩盖方向抵消；Miles与slime容差不同（0.03 vs 0.01） |
| NaN/Inf/溢出 | `found_inf_flag`跳步（slime/vime/Miles）、`torch.isfinite`检查、Megatron rerun state machine、verl grad overflow skip | 跳步、重跑、退出或仅记录 | 跳步会改变后续轨迹；rerun为alpha实验特性；torchtitan的`check_nan=False`是DTensor限制下的妥协；跳步后仍需追查根因 |
| 容差/重载配置 | AutoModel `resume_tolerance_profile` / `parity_tolerance_profile`、torchtitan `--no-seed-checkpoint` / `--import-result` / `--export-result` | 调整比较口径或跳过重建 | 放宽profile应以精确状态门通过为前提；`--no-seed-checkpoint`会改变对照的初始化语义 |
| 退化/修复开关 | `use_rollout_logprobs`（slime/vime）、TIS/MIS（slime/vime/Miles）、`--ci-disable-kl-checker`、`--recompute-logprobs-via-prefill`（Miles）、Miles `--extra-high-precision-layers-{hf,megatron}` | 改变算法/比较对象，或关闭检查器 | 属于"绕过/补偿"而非"对齐"：`use_rollout_logprobs`会切换`train_rollout_logprob_abs_diff`的比较对象；`--ci-disable-kl-checker`关闭后指标仍打印但不再阻断 |

大多数框架的熔断是分级的：`train_rollout_logprob_abs_diff`平时只是日志，仅在`--ci-test`下触发assert；`grad_norm`比对需要显式传入`--ci-save/load-grad-norm`；checkpoint robustness可按阶段跳过。**要让门禁真正阻断回归，需要将其接入默认执行的CI，而不是只留在可选脚本里。**

## 一次可复现的对齐实验怎么排

组织一次完整的精度对齐实验，遵循的原则是：**先用最便宜、最贴近误差源的观测确认"是否真不一致"，再逐层扩大覆盖，且每一步只改变单一维度。**

<div align="center">
  <img src="./pics/alignment-experiment-order.svg" alt="七步可复现训练精度对齐实验矩阵与WS2单变量消融阶梯" width="100%">
</div>

具体流程拆为七步，每步对应前文的一个层级：

1. **固定环境。** 记录上游commit、容器镜像、驱动/CUDA/PyTorch/TransformerEngine/flash-attn版本及GPU型号与卡数；将存储/计算/归约/优化器状态的dtype写成显式表；关闭dropout，明确设置TF32，记录seed以及`full_determinism`/`batch_invariant`开关状态。
2. **固定逻辑输入。** 锁定同一checkpoint（记录SHA-256或逐层参数hash）、tokenizer版本与tokenization policy、token ids、attention/action mask、padding方向、position ids与packed-sequence metadata；RL场景先用`--save-debug-rollout-data`/`--load-debug-rollout-data`或`--dump-details`固化rollout数据，避免采样随机性掩盖数值差。
3. **检验step-0的`dlogp`分布与尾部分位。** 在active token上按位置与rank汇总mean、p95、p99、max、`ratio0`、`approx_kl0`、`clipfrac0`，并输出最差位置的位置号、token id与两端logprob。结果超标时，沿WS2的A0→A1→A2→A3→A4阶梯单轴放开归因；确认干净后再进入下一步或算法侧调参。
4. **单步loss与`grad_norm`对照。** 在同一batch与同一输入下，借助`--ci-save/load-grad-norm`做跨并行配置比对，容差按框架基线选取（slime/vime 0.01、Miles 0.03、verl SFT `rtol=3e-2`），并注明比对粒度为全局还是逐层；失配时开启activation/dgrad/wgrad逐层dump。
5. **一步optimizer update落到参数hash与optimizer state。** 怀疑状态或梯度写入缺陷时，可将Adam的`beta1=beta2=0`以暴露原始梯度，或直接核对`exp_avg`、`exp_avg_sq`与FP32 master weights，捕获"loss与grad_norm正常但参数或状态写错"的隐患。
6. **多步golden轨迹回归。** 在固定数据顺序与seed下跑16–100步，对比逐step的loss与`grad_norm`。纯重构走bitwise轨（torchtitan `loss_compare`、Megatron `DeterministicTest`），跨硬件或内核改动走相对容差轨（Megatron 1%–5%、verl/AReaL SFT golden），定位首个分歧step后回退到逐层dump。
7. **并行矩阵与checkpoint resume分开验收。** 依次改动DP/FSDP、TP、CP、PP、EP，每次只变一维；CP场景可先跑slime式CPU数学测试验证缩放恒等式，再上GPU矩阵。checkpoint resume则将"恢复后的状态是否精确"（参数、optimizer、scheduler、RNG、data）与"恢复后的loss轨迹是否落在envelope内"分开验收，两者同时通过才算合格。

### 常见假阳性的指纹

对齐排查里最耗时的常是伪装成bug的噪声。下表归纳九类高频假阳性的观测指纹与排除动作：

| 假阳性来源 | 常见指纹 | 排除方式 | 源码对应 |
| --- | --- | --- | --- |
| RNG、数据顺序、dropout | 同配置两次运行loss微偏；换seed偏差扩大；`dlogp`分布每次变化 | 固定seed、关闭dropout、固化数据顺序或rollout dump；核对`full_determinism`是否覆盖数据与RNG | Megatron测试要求关dropout；slime/vime固定rollout dump；AutoModel的[`StatefulRNG`/`ScopedRNG`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/training/rng.py#L121-L160) |
| mask、tokenizer、padding | `dlogp`稀疏且大，集中在序列尾部或特定样本；`active_count`与预期不符 | 核对tokenizer版本、token ids对齐、mask长度、left/right padding与tied embeddings；先过WS2逻辑输入清单 | WS2的`Logical Input and Metadata Drift`；slime的`loss_masks`与`sum_of_sample_mean` |
| 拓扑与归约顺序 | 切换TP/CP/PP后出现均匀小量漂移；`grad_norm`变化比loss更显著 | 固定输入下只改单并行维度；用`grad_norm` save/load或CPU数学测试核对缩放；开启deterministic/batch-invariant复测 | slime `test_loss_cp_invariance.py`；vime/slime的parallel check；AutoModel TP/CP parity；torchtitan的NCCL配置 |
| FP8 / TE / 量化 | 逐层误差自某个FP8层起放大；切回fp32/bf16后消失；换scale/group size结果改变 | 将量化策略纳入对照变量；先做BF16 vs FP8逐层对比，区分表示误差与算术顺序；避免拿bf16阈值卡FP8 | WS2的`Quantization and Dequantization Drift`；AReaL FP8 hooks；pith-train FP8 kernel测试 |
| GPU SDC / 硬件异常 | 单个rank出现离群值、NaN或loss尖峰；同配置重跑不复现 | 用rerun state machine区分transient与persistent错误；对权重/激活做hash并跨节点多数表决 | Megatron rerun state machine |
| allreduce / NCCL非确定性 | 仅在多卡或特定rank数下出现；单卡或切换NCCL算法后消失 | 固定`NCCL_ALGO`/`NCCL_PROTO`/launch mode或暂关overlap；对比开启`torch.use_deterministic_algorithms`前后差异 | torchtitan `set_batch_invariance`的NCCL清单；verl `enable_full_determinism`；AReaL的deterministic env |
| stale产物 / 输出目录污染 | 切换commit后结果完全不变，或恢复轨迹异常；seed checkpoint来自上次运行 | 清空输出与checkpoint目录，每次运行使用独立目录；核对seed checkpoint与`--import-result`来源 | torchtitan的[`loss_compare.py`](https://github.com/pytorch/torchtitan/blob/3c6932c02f742c9289f9b027537289afa565eca0/scripts/loss_compare.py#L580-L584)只清理旧TensorBoard目录、不清理旧checkpoint目录 |
| 指标语义错位 | 首步`ppo_kl`非零而`train_rollout_logprob_abs_diff`正常；切换`use_rollout_logprobs`后数值突变 | 回看指标构造：比较old还是current logprob、per-rollout还是per-token聚合、分母口径为何 | slime `loss.py`的`train_rollout_logprob_abs_diff`；vime的`--get-mismatch-metrics`；Miles `debug_dump`字段 |
| 容差与环境错配 | 用fp32的`1e-5`卡bf16；用单卡容差卡多机；用1% loss容差要求逐层一致 | 核对阈值绑定的dtype、拓扑、步数与聚合方式；参考Megatron层深上界、RL-Kernel per-dtype分档与AutoModel两段式envelope | 第1节与第3节各框架阈值 |

另一类风险是覆盖不完整：**loss或`grad_norm`通过容差只覆盖标量层，仍可能漏掉optimizer state未恢复或方向相反的梯度抵消。** 例如参数hash一致但optimizer state仅打印warning未落盘，或两层梯度误差相互抵消令全局范数持平，因此第5层（optimizer state）与第6层（checkpoint resume）必须作为独立验收层保留。

## 证据范围与源码基线

本文的验证范围与未覆盖的运行时边界归纳如下：

- **可复现计算范围**：文中的数值算例全部来自纯CPU脚本[codes/dlogp_ledger.py](codes/dlogp_ledger.py)（torch 2.10.0 CPU，运行命令与完整输出见[codes/README.md](codes/README.md)），采用`[256, 4096]`随机logits与手工构造的错位计算`dlogp`分布及`expected_rel_bound`，用于展示分布形状与量级规律，不对应真实模型或GPU训练测量。
- **未执行GPU实测与未接默认CI项**：本文未在GPU集群上复跑各框架训练，真实模型下的`dlogp`量级、FP8与BF16逐层差距、ms-swift SP路径在不同CE实现下是否丢精度、AutoModel六阶段在多卡集群上的通过率以及Megatron层深上界在深层模型上的松紧度，均需在目标GPU环境实测确认。源码核对中可见多项测试尚未进入默认CI：Miles的`test_qwen3_0.6B_parallel_check.py`标记disabled；AutoModel的15个golden JSONL未被工作流引用；torchtitan的逐算子tracer位于`.claude/skills/`未接入CLI与CI；slime/vime的checkpoint测试未含数值断言；verl的PPO `check_results.py`未接工作流、SFT脚本中5段后端配置被注释；RL-Kernel的WS2仍为RFC；AReaL的nightly为placeholder；Axolotl的TP测试被skip；pith-train无GPU CI。
- **固定源码基线**：正文所有GitHub链接均锁定并核对于以下15个40位commit哈希。

| 框架 | 上游仓库 | 源码基线commit |
| --- | --- | --- |
| AReaL | `inclusionAI/AReaL` | `f289b989bc5d1930d5c6d592d335e2ffaf8c2f01` |
| verl | `volcengine/verl` | `10db40d0da4d59150bb389960b77585f81a89b8d` |
| slime | `THUDM/slime` | `4c193f1f37509cca70f0e88807a9305b70f63f4e` |
| Miles | `radixark/miles` | `3ccc2cb37eac2fc51844ac1b4cd4282e923708c1` |
| vime | `vllm-project/vime` | `fa0b6e909bfb578d72afc58011348ed902daf2e4` |
| ms-swift | `modelscope/ms-swift` | `637e8daff7fa787fed005c00e3bd8446758eea77` |
| LLaMA-Factory | `hiyouga/LlamaFactory` | `cabe59a343c89e343dd731798ea21f6fdf9989ca` |
| Axolotl | `axolotl-ai-cloud/axolotl` | `c8440999d34f0b4a2c4f4383f4fd84067c9aba44` |
| NVIDIA AutoModel | `NVIDIA-NeMo/Automodel` | `cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6` |
| torchtitan | `pytorch/torchtitan` | `3c6932c02f742c9289f9b027537289afa565eca0` |
| Megatron-LM | `NVIDIA/Megatron-LM` | `4fe0daffe4fc45efc231efc7b5bfc3018d81d516` |
| VeOmni | `ByteDance-Seed/VeOmni` | `e25c72f7c31ad7c315ff3a7ac628e75e50d3105f` |
| pith-train | `mlc-ai/pith-train` | `f62378ea3d9fab4533b90a2a3dfbe65e77495e08` |
| RL-Kernel | `RL-Align/RL-Kernel` | `0965ef488eaf7fce78f97be70c52d95de4895dcb` |
| Unsloth | `unslothai/unsloth` | `e1ae4756d9afe7fc5ba34e939fe5ba75dfb6e94e` |

如果只记一句话：**训练精度对齐不是"找一个阈值让loss对上"，而是先决定你在哪一层、拿哪两端、在什么环境与口径下比较，再决定阈值从哪里来；接口的价值在于让那一层能被看见，熔断的价值在于让它在无人值守时真的能停下。** 与本文互补的阅读路径是：先看[FSDP2系统学习教程](../fsdp2/readme.md)理解分片与DTensor的数值路径，再看[DualPipe深度解析](../dualpipe/deep-dive.md)理解调度与重算对应的执行边界，最后回到[五个训练框架的逐方法横向调研](../../rlhf/training-backend-landscape/readme.md)对照并行与状态设计。

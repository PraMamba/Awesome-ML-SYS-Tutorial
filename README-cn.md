# Awesome-ML-SYS-Tutorial

## [English README](./README.md) | [简体中文](./README-cn.md)

My learning notes for ML SYS.

断断续续写这个系列的博客一年多了，这个博客也几乎快要写成 RL Infra Learning Note 了 😂

经常看到有朋友讨论 ML SYS 或者 AI Infra 值不值得入行，以及如何开始。每个人的选择各有不同，对我而言，我只是想**追求算法上的真理**：

> 非常多的 paper 得出的 RL 结论，都是建立在开源社区可能漏洞极其多的 RL infra 上。我自己参加 RL infra 开发一年多，见到众多社区的大佬都殚精竭虑辛勤付出，但是事实上无论是开源还是各大公司内部，RL infra 仍旧有着非常多问题，基于这些有问题的基建得到的上层结论是否正确，这事非常值得反馈的。我在今年 ICLR review 的时候，就经常问我分到的 paper，“如果你们采用的框架本身实现就有问题，你们的结论还能成立么？”尽管我从没为了这个理由扣他人的分，但是没有一个人能给出解决我心头疑惑的答案。
> 
> 因此，我认识的一些大佬会乐于参加 infra 的开发，甚至绝大多数时间都在做基建上，为了严格确定自己接下来要做的算法具有正确的基础。我非常佩服他们，我也认同这样的严谨性，他们是我的榜样。我们 SGLang RL 社区也是如此，这么多人力，这么多时间，我们都希望提供尽可能正确且简洁的 RL 基础，无论是公司训练模型，还是研究者展开新的算法，希望能真正服务到社区每个人。感谢大家的认可，也期待感兴趣的朋友联系我，加入我们！

兜兜转转一年，这就是目前让我坚持继续做 Infra 的决心，**为了做出正确的基础建设，为社区得到正确的结论做出自己的贡献**。

言归正传，这一系列博客是我从 2024 年 8 月，在科研的契机下使用了 [SGLang](https://github.com/sgl-project/sglang) 后，逐渐开始学习 ML SYS 的笔记。大体上是我本人所写，内容主要是 RL infra，在线/离线推理系统，以及一些 AI Infra 的基本功。一年来，从最开始两三篇文章，三五十个 Github Star，到现在 Star 超过 4.5K，而我也成了技术圈小网红，真是承蒙厚爱，不甚荣幸。

**感谢我的导师顾全全教授、盛颖博士和郑怜悯博士**，他们在我对 AI Infra 的学习、职业选择与人生道路上中给予了我极大的帮助和指导。尽管由于个人原因，我已经不在 UCLA 继续攻读博士学位了，本科毕业后的这段旅程仍旧是无比宝贵的经历。目前我已经全职加入了 RadixArk 公司，继续做 RL Infra 相关的研究，我们会持续通过我的博客，在非官方渠道分享 AI Infra 相关的技术和思考。**也希望大家联系我们，加入 SGLang 开源社区，一同打造改变世界，值得一生引以为傲的开源 AI Infra！**

<!-- 一直以来对 ML + SYS 很感兴趣，苦于本科没有学好 ML，更没学好 SYS，但是读博了觉得自己应该可以在这方面试一试。

有如此打算，一来是我发觉组里很多能力出众的高年级学长们做的是 ML Theory + Application。不过，真的把一个 Theory 落到一个良好的 Application 上，即便是他们这样让我敬佩的 theory researcher，也有着一定挑战。在我入学前，组里有两篇让我眼前一亮的工作 [SPIN](https://github.com/uclaml/SPIN) 和 [SPPO](https://github.com/uclaml/SPPO)。工作本身都有非常棒的价值，但是如果在工程/系统上优化好，想来可以有更好的影响力。

此外，博士入学前的暑假，我和组里同学做了一个 In-context Learning for Agent 的工作 [COPS](https://github.com/uclaml/COPS)，比较符合我的审美。我们就两个人主力干活，一个大哥推理论，而我负责在工程/系统上实现。这种工作模式让我的体感非常舒适，基于此，我甚至得出一个粗糙的结论：

$$
\dfrac{\text{Theory}+\text{System}}{2}=\text{Application}
$$

这就是我想做 ML + SYS 的初衷了。所以从 2024 年的夏季开始，我开始慢慢上手 ML + SYS 这个尚且方兴未艾的领域。需要学习的实在太多了，有的在一些平台（譬如知乎和 HuggingFace Blog）上已经有了很好的资料，但是其他部分仍有所欠缺。所以，这个 repo 主要记载了我自己的一些学习笔记/读后感/思索/参考过的资料 etc，我姑且按照自己的大版图进行分类，也欢迎大家 PR。每一个大的板块，倒叙阅读就是我的学习过程，欢迎大家参考此路径上手。 -->

## Omni Model 推理札记

- [Codec、RVQ、Dual AR、Thinker-Talker——深入 Qwen3-Omni 与 S2 Pro 的 Omni 模型推理流程](./transformers/omni/readme.md)：分析 Qwen3-Omni 与 S2 Pro 的 Omni 模型推理流程，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/2023413564229042799)和[英文版本](./transformers/omni/readme-en.md)。
- [当 SGLang OOM 的时候，究竟在 OOM 什么？](./sglang/kvcache-code-walk-through/mem-fraction-static.md)：分析 SGLang Omni 在 OOM 的时候，究竟在 OOM 什么，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/2041811635405336677)和[英文版本](./sglang/kvcache-code-walk-through/mem-fraction-static-en.md)。
- [SGLang Omni：从 decode 计算特性出发，重新设计多 stage 生成模型的推理框架](./sglang/sglang-omni/why-sglang-omni.md)：为什么 multi-stage decoding 才是划分模型的正确视角、multi-stage decoding 模型有什么计算共性，以及 SGLang Omni 的调度解耦 / 通信分层 / 显存隔离三层设计。同样刊载于[英文版本](./sglang/sglang-omni/why-sglang-omni-en.md)和[知乎：SGLang Omni：从 decode 计算特性出发，重新设计多 stage 生成模型的推理框架](https://zhuanlan.zhihu.com/p/2043972741326451200)。
- [深入浅出 SGLang Omni 对 TTS 模型的优化思路](./sglang/sglang-omni/tts-optimization-zh.md)：我们如何把 Higgs 与 MOSS-TTS-Local 的 TTS serving 在 SGLang-Omni 上做到 1.9–3.4× 加速——encoder LRU caching、delay-pattern / backbone+inner 的 codec 调度、CUDA Graph + async CPU–GPU decode，以及 vocoder batching / windowed streaming。同样刊载[英文版本](./sglang/sglang-omni/tts-optimization.md)和[知乎：深入浅出 SGLang Omni 对 TTS 模型的优化思路](https://zhuanlan.zhihu.com/p/2054821717529343214)。
- [生命周期与框架抽象：SGLang Omni TTS Serving 重构](./sglang/sglang-omni/tts-refactor-zh.md)：我们如何为六个架构各异的 TTS 后端抽象出 engine 启动、状态传输、缓存、vocoder 生命周期和调度等公共机制；重构净删除 2840 行 non-test 实现代码，并降低了新模型接入生产级 Serving 的成本。同样刊载于[英文版本](./sglang/sglang-omni/tts-refactor.md)。
- [重新审视 CPU 资源作为语音模型 Serving 过程的一等公民](./sglang/sglang-omni/cpu-first-class-citizen-zh.md)：CI 上跨轮 4 倍的吞吐波动最终查到主机 CPU 争用而非任何代码改动；用 PSI 与每请求 CPU 毫秒数区分 SMT sibling 导致的 cycle 膨胀与排队等核，并做了一个拓扑感知的 CPU allocator——重争用下能保住 92% 到 100% 的干净吞吐，但搬到没有争用的生产机器上收益几乎归零。同样刊载于[英文版本](./sglang/sglang-omni/cpu-first-class-citizen.md)。
- [从一次 Batch Size 争论，思考 SGLang Omni 的性能验证与调度取舍](./sglang/sglang-omni/batch.md)：通过 MiniCPM-o Code2Wav 的收集策略、batch 上限和提前返回实验，分析局部等待与端到端性能的取舍，以及如何用 CPU 资源控制、重复实验和质量验证决定默认配置。同样刊载于[英文版本](./sglang/sglang-omni/batch-en.md)和[知乎](https://zhuanlan.zhihu.com/p/2085229719906272144)。
- [Voxt：拓展语音听写的质量与延迟前沿](./sglang/sglang-omni/voxt-dictation-zh.md)：基于 SGLang Omni 的 macOS 开源 voice agent 应用 Voxt 如何在说话期间完成语音识别与 LLM 润色，将停止后的等待压至常数级。同样刊载于[英文版本](./sglang/sglang-omni/voxt-dictation.md)。
- [LLM Backbone + RVQ 多码本自回归生成：跨领域迁移设计笔记](./sglang/sglang-omni/llm-backbone-with-rvq-zh.md)：将 LLM backbone 作为多码本 RVQ 离散序列自回归生成器的模态无关设计范式，涵盖码本几何、残差顺序约束、四种生成策略、两类回避方案与跨模态迁移清单。

## RLHF System 开发笔记

### slime 框架

- [从第一性原理出发，统一 VLM 与 LLM 的 Multi-Turn Agentic RL](./rlhf/slime/vlm-multi-turn/readme.md)：介绍 slime 与 Miles 框架对 VLM 与 LLM 的 Multi-Turn Agentic RL 的实现，同样刊载[英文版本](./rlhf/slime/vlm-multi-turn/readme-en.md)和[Zhihu](https://zhuanlan.zhihu.com/p/1999486437280745217)。
- [致敬 Kimi K2：基于 slime 的全流程 INT4 量化感知训练方案](./rlhf/slime/int4/readme.md)：介绍 slime 框架对 INT4 量化感知训练的实现，同样刊载[英文版本](./rlhf/slime/int4/readme-en.md)和[Zhihu](https://zhuanlan.zhihu.com/p/1999403679393014924)。
- 【Not finished】[让速度与精度同在：全面解决 RL 中的训推不一致问题](./rlhf/slime/mismatch/blog-cn.md)：介绍 slime 框架对训推不一致问题提供的两种解决方案：通过 kernel 层面对齐实现完美的 True On-Policy 训练，以及基于 TIS/MIS 等算法来缓解训推不一致的影响。同样刊载[英文版本](./rlhf/slime/mismatch/blog-en.md)。
- [Support FSDP2 as A Training Backend for slime](./rlhf/slime/fsdp/readme.md)：在 slime 中新增了 FSDP 作为训练后端，并与 Megatron 完成对齐。FSDP 能够更加灵活支持诸如 Qwen3-Next/gpt-oss 等架构创新的模型，并且有助于我们进一步支持 VLM RL。同样刊载[英文版本](./rlhf/slime/fsdp/readme_en.md)和[知乎](https://zhuanlan.zhihu.com/p/1979141713449742500)。
- [Unified FP8: Moving Beyond Mixed Precision for Stable and Accelerated MoE RL](./rlhf/slime/fp8/readme.md)：在 RL 中完全使用 FP8 进行采样（Rollout）和训练（Training），同样刊载[英文版本](./rlhf/slime/fp8/readme_en.md)和[知乎](https://zhuanlan.zhihu.com/p/1974681194017865986)。
- [Power Up Speculative Decoding In Reinforcement Learning](./rlhf/slime/spec/readme.md)：将 speculative decoding 引入到了 RL 的采样流程中，在 batch size 合适的情况下，采样速度得到了显著提升；并且，draft model 也会在训练过程中更新。相较于冻结 draft model 的做法，accepted length 持续维持在较高水平，产生长期稳定的正收益。同样刊载[英文版本](./rlhf/slime/spec/readme-en.md)。
- [深入浅出 slime RL 框架的优雅设计与源码](./rlhf/slime/code-walk-through/readme.md)：slime 源码赏析，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1946402397409740613)和[英文版本](./rlhf/slime/code-walk-through/readme_en.md)。
- [被移除的FSDP2后端：slime最后一个成熟快照的机制走读](./rlhf/slime/fsdp2-internals/readme.md)：走读 slime 移除前最后一个成熟 FSDP2 后端快照的初始化、分片、权重同步与训练流水线机制。
- [Pending Review] [slime FSDP Setup Guide](./rlhf/slime/fsdp/release_log/setup_fsdp.md)：记录如何在 slime 上测试 FSDP，包括 H 卡和 B 卡，以及 Colocate 和 Disaggregated 两种 placement 方式。
- [Pending Review] [PPO 中 GAE 的分 chunk 并行计算（基于 slime 的实现）](./rlhf/slime/batch-GAE/ppo-gae-chunk.md)：将标准 GAE 的后向递推改写为基于 chunk 的并行前缀扫描，在长序列场景下大幅缓解 GAE 计算瓶颈，在 slime 中实现约 100×–300× 加速。同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1975237289425798560)。

### AReal 框架

- [AReal Code Walk Through](./rlhf/areal/code-walk-through_CN.md) AReal 源码赏析，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1983417813080236770)和[英文版本](./rlhf/areal/code-walk-through_EN.md)。
- [AReaL V2：微服务化与权重更新](./rlhf/areal/v2-service/readme.md)：解析 AReaL V2 的微服务拆分架构、控制面调度与权重广播更新机制。
- [AReaL的staleness、软暂停与解耦损失：旧数据如何变成可定价的梯度方差](./rlhf/areal/async-admission/readme.md)：分析异步 RL 中的 staleness 准入控制、软暂停背压与解耦损失对梯度方差的约束。
- [Archon训练引擎的并行初始化：TP、CP、AC、compile、FSDP，以及不在主序列里的PP与EP](./rlhf/areal/archon/readme.md)：拆解 Archon 引擎改写模型状态的并行初始化顺序约束，以及 PP 外层循环与 EP 分支的集成方式。



### 系统设计与优化

- [深入浅出 DeepSeek MoE，EP 与 FSDP 经典二次开发](./rlhf/sys-design/readme-4.md)：深入浅出 DeepSeek MoE，EP 与 FSDP 经典二次开发，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1990790333823481023)和[英文版本](./rlhf/sys-design/readme-4-en.md)。考虑到知乎的公式渲染更好，欢迎大家优先阅读知乎版本。
- [RL 系统深思：深入理解权重更新机制](./rlhf/sys-design/readme-1.md)：半年工作的总结，深入理解权重更新机制，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1925210722704531547)和[英文版本](./rlhf/sys-design/readme-1-EN.md)。
- [RL 系统深思：FSDP 训练后端](./rlhf/sys-design/readme-2.md)：讨论 FSDP 的原理和实现，以及分析 verl 的 FSDP 使用。同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1929115059113693341)和[英文版本](./rlhf/sys-design/readme-2-en.md)。
- [Awex的零冗余权重交换：把不一致的并行布局算成超矩形交集，再把数据写进推理端已有的显存](./rlhf/awex-weight-exchange/readme.md)：解析 Awex 如何通过超矩形交集求解异构并行切分映射，实现零冗余显存直写权重同步。
- [labs-molt：Agent契约、FSDP2与vLLM之间的状态所有权](./rlhf/labs-molt/readme.md)：剖析 labs-molt 的 Agent 轨迹账本契约，以及 FSDP2 训练端与 vLLM 推理端之间的跨进程状态所有权边界。
- [在线蒸馏的三条路线：verl MOPD、KDFlow与ms-swift DFT/Channel Loss](./rlhf/online-distillation/readme.md)：源码对照三条在线蒸馏与无教师损失路线，厘清教师分布信号、logprob 传输与损失构造差异。
- [RL-Kernel：RL执行层的算子调度、执行合约与权重桥](./rlhf/rl-kernel/readme.md)：走读 RL-Kernel 执行层的算子调度、执行合约、C++/CUDA 扩展与权重桥设计。
- [Vime源码走读：Agent适配层、双引擎后端与Ray编排的状态边界](./rlhf/vime/readme.md)：拆解 Vime 的 Agent 适配层、Megatron/推理双引擎后端以及 Ray 编排层的状态所有权边界。
- [Pending Review] [RL 系统深思：Megatron](./rlhf/sys-design/readme-3.md)：Megatron 的基本特性浅析，重点分析 Megatron 在 RL 框架中的使用。
- [扩展 OpenRLHF 的推理引擎](./rlhf/OpenRLHF/develop-log.md)：将 SGLang 接入到 OpenRLHF 的开发笔记，整个过程非常痛苦，而且目前还有 nccl hang error，已经直接联系了 deepspeed core contributor 在修复了。
- [Pending Review] [SGLang as rollout engine of GRPO trainer](./rlhf/GRPO/SGLang_GRPO.md)：介绍如何将 SGLang 作为 TRL 中 GRPO Trainer 的推理后端，GRPO 是 PPO 的变体，在优化数学推理能力的同时优化 PPO 的内存使用。
- [Pending Review] [Light-DuoAttention：用 CuTeDSL 实现高效长上下文推理](./sglang/light-duoattention/light-duoattention.md)：介绍 DuoAttention，一种为了长上下文推理设计的解决方案，并使用 CuteDSL 实现 DuoAttention 并且在 SGLang 上支持并验证，同样刊载于 [知乎](https://zhuanlan.zhihu.com/p/1984978732436431358)。

### verl 框架

- [通过 Torch Memory Snapshot 分析 VLM RL 训练中的显存泄露问题](./torch/mem-snapshot/readme.md)：分析 SGLang 的显存泄露问题，以及解决方案，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1943202817247519535)和[英文版本](./torch/mem-snapshot/readme-en.md)。
- [Latency optimization for weight updates](./sglang/latency-accelerate-for-weight-updates/readme.md)：一次对效率的 debug 过程，同样刊载于[记一次对 SGLang weight update latency 的优化](https://zhuanlan.zhihu.com/p/9908228168)。
- [深入浅出理解 verl 源码（初始化）](./rlhf/verl/multi-turn/code-walk-through/readme.md)：同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1920751852749849692)，还有[英文版本](./rlhf/verl/multi-turn/code-walk-through/readme_EN.md)。
- [深入浅出理解 verl 源码（Rollout）](./rlhf/verl/multi-turn/code-walk-through/readme-2.md)：同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1923349757566388159)，还有[英文版本](./rlhf/verl/multi-turn/code-walk-through/readme-2-EN.md)。
- [verl异步rollout的恢复、版本准入与权重同步：一条64K CoT撞上权重更新之后](./rlhf/verl/async-rollout-recovery/readme.md)：走读 verl 异步 rollout 在权重更新触发后的在途长序列恢复、policy version 准入与权重同步边界。
- [Pending Review] [深入浅出理解 verl 源码（Make Experience）](./rlhf/verl/multi-turn/code-walk-through/readme-3.md)：分析 verl 中 make experience 部分的逻辑。
- [AgentLoop 源码浅析](./rlhf/verl/multi-turn/code-walk-through/readme-6.md): 分析 verl 中基于 AgentLoop 的 multi-turn RL 的实现。
- [verl 参数速览](./rlhf/verl/multi-turn/code-walk-through/readme-5.md)：verl 参数速览，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1925041836998783250)，还有[英文版本](./rlhf/verl/multi-turn/code-walk-through/readme-5-EN.md)。
- [从 tokenizer 视角来分析 Agentic 多轮训练的复杂性](./rlhf/verl/multi-turn/fast_tokenization/multiturn_tokenization_and_masking_ZH.md)：同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1917126584806139373)和[英文版本](./rlhf/verl/multi-turn/fast_tokenization/multiturn_tokenization_and_masking.md)。
- [Pending Review] [DAPO Dynamic Filtering 实现与 Batch Size 解析](./rlhf/verl/multi-turn/code-walk-through/dapo.md)：探索通过将 prompt 补齐到更小的 batch size 实现更高的并行度。
- [系统性分析 verl multi-turn training 的时间消耗](./rlhf/verl/multi-turn/tool_examples/profile.md)：verl 多轮交互与工具调用 profile 分析，还有[英文版本](./rlhf/verl/multi-turn/tool_examples/profile_en.md)和[知乎](https://zhuanlan.zhihu.com/p/1929748460212552414)。
- [SGLang, verl, OpenBMB 与清华大学团队联合开源：在主流 RLHF 框架上首次支持多轮交互与工具调用](./rlhf/verl/multi-turn/release_log/verl-multiturn-rollout-Release_ZH.md)：在主流 RLHF 框架上首次支持多轮交互与工具调用，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1906007821889283171)。
- [Search-R1 & veRL-SGLang: Train LLMs with Multi-Turn RL to Reason and Call a Search Engine](./rlhf/verl/multi-turn/tool_examples/verl-multiturn-searchR1-like_ZH.md)：整合 Search-R1 framework 到 verl-sglang 生态，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1912156329751081620)。
- [SGLang-veRL Server：从 Engine 到 Server，我们需要更灵活的 RLHF rollout 接口](./rlhf/verl/server-based/veRL-server-based-rollout.md)：为了实现更复杂的 RLHF 系统，我们逐步将 veRL 当中的 rollout engine 替代为 rollout server，同样刊载于[知乎：SGLang-veRL Server](https://zhuanlan.zhihu.com/p/1890631652486665464)。
- [HybridFlow veRL 原文浅析](./rlhf/verl/readme.md)：SGLang 的 hybrid engine 的原理与实现，同样刊载于[知乎：HybridFlow veRL 原文浅析](https://zhuanlan.zhihu.com/p/24682036412)。

### OpenRLHF 框架

- [图解大模型RLHF系列之：人人都能看懂的PPO原理与源码解读](https://zhuanlan.zhihu.com/p/677607581)以及[图解OpenRLHF中基于Ray的分布式训练流程](https://zhuanlan.zhihu.com/p/12871616401)：猛猿小姐姐的非常好的 RLHF 入门资料，看了之后会对 RLHF 的计算流以及 OpenRLHF PPO 的框架有很好的理解，我自己也补充了写自己的理解在 [RLHF 的计算流](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/tree/main/rlhf/OpenRLHF#rlhf-%E7%9A%84%E8%AE%A1%E7%AE%97%E6%B5%81)。
- [浅析以 OpenRLHF 为代表的 post-training 系统的计算流程](./rlhf/OpenRLHF/readme.md)：基于猛猿小姐姐的文章再做补充，Github native 渲染的巨烂，甚至看[知乎](https://zhuanlan.zhihu.com/p/16370000391)好了。


### 算法与理论

- [dots3-note Preview：为了挑战 IMO，LLM 选手做了什么](./sglang/dots3-note/readme.md)：TEMPO 的 macro-step 与生成式 critic 如何重塑超长程 agentic RL，以及 40 到 50 小时、数千轮交互的 agent 给 inference 带来的新问题——512K 窗口下 MLA 与 hybrid SWA 的 KV 显存账、上下文裁剪导致的 cache 失效与周期性 re-prefill，以及 DSA indexer 在重算中的开销占比。同样刊载于[英文版本](./sglang/dots3-note/readme-en.md)和[知乎](https://zhuanlan.zhihu.com/p/2072662462084731844)。
- [Kimi K1.5: Long Context RL 的成功实践](./rlhf/partial-rollout/readme.md)：Long Context RLHF 的工业级实现，一直很喜欢 kimi 团队的技术报告，同样刊载于 [Kimi K1.5: Long Context RL 的成功实践](https://zhuanlan.zhihu.com/p/1894282607325344277)。
- [Agent Harness 如何接入 RL：2026 年开源基础设施的真实架构版图](./rlhf/agent-harness-rl/readme.md)：把现成 agent harness 保留自己的执行循环、只在 LLM API 边界接入训练基础设施的源码级调研——两种所有权与三种集成边界、一次模型调用至少要保存的调用元组、重分词漂移为什么让 `log pi` 不再是原条件概率、十个候选实现与四个反例、捕获之后的分段与奖励分组/policy version/retry 去重等不变量，以及一条面向选型的验收链。本文只做官方资料与源码的静态审计，所有引用锁定在本地复核过的 commit 上，没有跑 GPU 训练。
- [让 Token 持续流动：16 个开源 RL 框架的异步训练基础设施横向调研](./rlhf/async-rl-training-landscape/readme.md)：把 16 个仍在活跃维护的 RL / post-training 框架固定 commit 逐个读源码后的横向调研——同步 RL 循环的七个阶段与 decode 被 KV cache 读带宽锁死的成本、生成与训练拆开之后必须显式回答的四类设计问题（编排与控制、数据通路与准入、权重回传与生效、旧数据与在途状态的一致性），以及七个正交的设计维度。每个维度先回答一个基本设计问题、再归纳方法并给出框架映射，然后逐方法比较各框架的实际执行机制与实现分岔，每条断言落到「仓库 + commit + 文件行号」，最后收束维度之间的耦合与三个仍然开放的问题。本文不做任何框架实测。
- [同一个设计问题，五种工程答案：五个大模型训练框架的逐方法横向调研](./rlhf/training-backend-landscape/readme.md)：沿十个基本设计决策拆解 Megatron-LM、DeepSpeed、torchtitan、NVIDIA AutoModel 与 pith-train——并行拓扑的推导、状态的分布与每卡静态开销、通信的发起时机与重叠、微批在流水线上的排布、中间结果的保存与重算、主权重副本与精度预算、检查点的格式与重分片、模型接入与配置面、专家的分布与 token 路由，以及并行执行的等价性验证。每个维度先归纳方法并给分类表，再按方法逐个框架写实现，最后收拢同方法内的分岔；事实以本地源码固定 commit 为依据。
- [Rule-based Reward](https://zhuanlan.zhihu.com/p/13211508979)：这篇只有知乎，浅浅写了写，老实说原文写的我并不太喜欢，但是 determined reward 确实 charming。
- [SWE-Bench：如何构造 LLM 时代的优秀 Benchmark](https://zhuanlan.zhihu.com/p/16292266518)，基于 SWE-Bench 的论文阅读笔记，如何构造好的 benchmark 以为 post-training 提供细粒度 reward，是永恒且美妙的话题。
- [浅析主流 Alignment 算法与 NeMo-Aligner 框架](https://zhuanlan.zhihu.com/p/5220718268)


## SGLang 学习笔记

### SGLang Diffusion 学习笔记

- [基于 SGLang Chunked-Prefill 支持 Block-Wise Diffusion LLM](./sglang/diffusion-llm/readme.md)：介绍 SGLang 中支持 LLaDA2.0-flash-CAP 的实现，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1985516215326749534)和[英文版本](./sglang/diffusion-llm/readme-en.md)。
- [SGLang Diffusion Code Walk Through](./sglang/code-walk-through/sgl_diffusion.md)：diffusion model 的基础原理，以及一个请求被 SGLang-Diffusion 处理的全过程，同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1982441236066480797)和[英文版本](./sglang/code-walk-through/sgl_diffusion_en.md)。

### 核心架构与优化

- [从 KV Cache 到 Zero Overhead Scheduling，一文读懂 SGLang 的调度巧思](./sglang/scheduler/readme.md)：同样刊载于[知乎](https://zhuanlan.zhihu.com/p/1992587332189197731)和[英文版本](./sglang/scheduler/readme-en.md)。
- [SGLang Code Walk Through](./sglang/code-walk-through/readme.md)：一个请求被 SGLang Engine 处理的全过程，还有一些 part 没有完成，但是大多地方已经 okay，也让很多 SGLang begginer 就此开始。这里还有[中文版本](./sglang/code-walk-through/readme-CN.md)。
<!-- - [Walk Through SGLang / VLLM Worker](./sglang/sglang-worker/readme.md)：SGLang 的代码不完全解析，同样刊载于 [Walk Through SGLang / VLLM Worker](https://zhuanlan.zhihu.com/p/6363614076)，这次我们还贴心提供了[英文版本](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/main/sglang/sglang-worker/readme.md)。更详细的解析应该参考 [SGLang Code Walk Through](./sglang/code-walk-through/readme.md)，这个只是辅助看看。 -->
- [Pending Review] [Walk Through SGLang Scheduler](./sglang/sglang-scheduler/readme-CN.md)：SGLang Scheduler 的代码不完全解析。
- [Pending Review] [KV Cache Code Walkthrough](./sglang/kvcache-code-walk-through/readme.md)：KV cache 管理实现的概览，从 Scheduler 组件开始，详细说明 prefill 和 decode 阶段中 KV cache 和内存池的更新过程。
- [Pending Review] [SGLang 多模态请求生命周期：以 Qwen2.5-VL 为例的架构级深度解析](./sglang/code-walk-through/multimodal_request_lifecycle.md)：以 Qwen2.5-VL 为参考模型，提供对 SGLang 框架内多模态请求处理流程的详细剖析。
- [Pending Review] [How A Model is Loaded in Hugging Face and SGLang](./sglang/how-model-is-loaded/readme.md)：记录模型在 Hugging Face 和 SGLang 中的加载过程，帮助理解权重加载机制。
- [Pending Review] [Speculative Decoding](./sglang/speculative-decoding/speculative-decoding.md)：介绍 speculative decoding 优化技术，利用较小的 draft model 预测下一个 K 个 token，实现最高 K 倍的加速。
- [Pending Review] [Zero-Overhead Batch Scheduler](./sglang/zero-overhead-scheduler/zero-overhead-batch-scheduler.md)：介绍零开销批处理调度器，解决传统推理系统中 CPU 调度和 GPU 计算串行执行导致的 GPU Bubble 问题。
- [Pending Review] [Data Parallelism Attention](./sglang/dp-attention/readme.md)：详细介绍 DP Attention 的原理与实现，针对 DeepSeek 等使用 MLA 且只有一个 KV head 的模型，避免 tensor parallelism 导致的 KV cache 重复。
- [浅析 SGLang 框架的量化设计与思路](./sglang/quantization/quantization_architecture.md)：同样刊载于[知乎：浅析 SGLang 框架的量化设计与思路](https://zhuanlan.zhihu.com/p/1971183020338832111)还有[英文版本](./sglang/quantization/quantization_architecture_en.md)。
- [Constraint Decoding 的概念、方法与优化](./sglang/constraint-decoding/readme.md)：同样刊载于[知乎：一文理解 Constraint Decoding 的概念、方法与优化](https://zhuanlan.zhihu.com/p/18336995950)。
- [Pending Review] [Online Update Weights](./sglang/online-update-weights/readme.md)：介绍 SGLang 中 `online_update_weights` 接口的实现，区别于从磁盘读取权重的 `update_weights`，该接口从训练 engine 中直接通过 nccl 广播新的权重。
- [Pending Review] [SGLang Verl Engine 优化解析](./sglang/sglang-verl-engine/readme.md)：解析 SGLang 中 verl engine 的优化，包括 `update_weights_from_tensor` 等接口的实现。
- [Latency Accelerate For Weight Updates](./sglang/latency-accelerate-for-weight-updates/readme-CN.md)

### 使用与实践

- [Pending Review] [Qwen3-Coder Usage](./sglang/qwen/coder.md)：介绍如何在 SGLang 中使用 Qwen3-coder，包括 tool-parser 的使用。
- [Pending Review] [NVIDIA Dynamo](./sglang/nvidia-dynamo/dynamo.md)：介绍 NVIDIA Dynamo，一个为多节点分布式环境中的生成式 AI 和推理模型服务设计的高吞吐量低延迟推理框架。
- [查看 HuggingFace 模型结构](https://zhuanlan.zhihu.com/p/9912733791)
- [SGLang 后端原文解析](https://zhuanlan.zhihu.com/p/716543182)
- [Reward / Embed Model Sever Engine 现状浅析](https://zhuanlan.zhihu.com/p/4148050391)
- [小白视角：vllm 迁移到 SGLang 的体验与收获](https://zhuanlan.zhihu.com/p/714833359)
- [小白视角：利用 SGL 来 Serve Embedding Model](https://zhuanlan.zhihu.com/p/715805386)
- [小白视角：利用 vllm serve 新的 Embedding Model](https://zhuanlan.zhihu.com/p/715857723)

## Scheduling and Routing

- [Mooncake：将 P / D 分离进行到底](https://zhuanlan.zhihu.com/p/1711346141)
- [prefill 和 decode 该分离到不同的卡上么？](https://zhuanlan.zhihu.com/p/1280567902)
- [基于 chunked prefill 理解 prefill 和 decode 的计算特性](https://zhuanlan.zhihu.com/p/718715866)
- [ModelServer：基于 SGLang 的前端分发系统](https://zhuanlan.zhihu.com/p/718015016)


## ML System 基本功

### Transformers & Model Architecture

- [Pending Review] [Transformer中的交叉注意力机制](./transformers/attention/cross_attention.md)：介绍 Transformer 中的交叉注意力机制，允许解码器访问和使用编码器的相关信息，同样有[英文版本](./transformers/attention/cross_attention_en.md)。
- [一文理解 special tokens 和 chat template](./transformers/special_tokens/special_tokens.md)：同样记录于知乎 [一文理解 special tokens 和 chat template](https://zhuanlan.zhihu.com/p/17052593700)。
- [从「压缩记忆」到「稀疏读取」：DeepSeek-V4 CSA（Compressed Sparse Attention）深度解析](./transformers/compressed_sparse_attention/deep-dive.md)：深入解析 DeepSeek-V4 CSA 的历史 token 压缩记忆、稀疏索引读取、FLOP 账本与长上下文推理影响。
- [给残差更新装一只阀门，还是把残差流拓成多车道？——Gated Residual、mHC 与 Qwen3.8-Flash-Next](./transformers/gated_residual/deep-dive.md)：沿 Highway、GTrXL、ReZero 到 Hyper-Connections、mHC 与 Qwen3.8-Flash-Next 走读残差门控与双随机多流约束，并对照 Transformers、SGLang 与 Megatron 源码。
- [KDA 线性注意力：从 Delta Rule 快权重到 Kimi Linear 生产内核](./transformers/kda_linear_attention/deep-dive.md)：从 Delta Rule 快权重与逐通道遗忘门推导 Kimi Delta Attention，并走读 Kimi Linear 生产内核实现。

### CUDA & GPU

- [再探 CUDA Graph：核心机制、多图复用以及 Dual AR 模型的统一覆盖优化](./torch/cuda-graph/readme-2.md)：同样刊载于[知乎](https://zhuanlan.zhihu.com/p/2017950447520980998)和[英文版](./torch/cuda-graph/readme-2-en.md)。
- [基于 torch-memory-savor 浅析 CUDA Graph](./torch/cuda-graph/readme.md)：同样刊载于[知乎：基于 torch-memory-savor 浅析 CUDA Graph](https://zhuanlan.zhihu.com/p/1921726788574360686)和[英文版](./torch/cuda-graph/readme_en.md)。
- [自研kernel的接入契约：ForgeTrain的配置选择、张量ABI与训练流水线](./kernels/forgetrain/readme.md)：解析 ForgeTrain 如何通过配置路由、张量 ABI 约束与算子契约将自研 kernel 接入训练流水线。
- [Unsloth的加速账本：单卡微调中的kernel、显存、精度与并行边界](./torch/unsloth/readme.md)：从源码拆解 Unsloth 在 Triton kernel、显存压缩、精度取舍与并行边界上的真实收益与限制。

### Distributed Training & Communication

- [FSDP2 系统学习教程](./torch/fsdp2/readme.md)：从分布式训练基础到组合并行（FSDP+TP），共 7 个阶段、22 个可运行脚本的系统教程，需要 PyTorch >= 2.4。
- [DeepEP 深度学习笔记：从 MoE 的 token 搬运，到拓扑、显存布局与计算通信重叠](./torch/deepep/deep-dive.md)：从 token、token-rank 对与 token-expert 对三层计数对象讲到 dispatch/combine 的矩阵写法与可复算的通信量，再逐层拆开 V1 的 normal 与 low-latency 两条路径、V2 的 `ElasticBuffer` 与 `EPHandle` 接口、SM 与 QP 的解析估算，以及 Megatron-LM、SGLang、verl 与 vLLM 四条接入边界。配套两个纯 CPU 教学实现（单进程与四 rank Gloo）和逐式、逐图复核记录，所有源码链接锁定固定 commit。
- [DualPipe 深度解析：当流水线填满之后，通信躲到哪里去了](./torch/dualpipe/deep-dive.md)：先把调度边界上的气泡和 stage 内部的通信等待分开，再沿 GPipe、1F1B、Zero Bubble、DualPipe、DualPipeV 一条时间线推导稳态配对下标、重算气泡与显存的统一口径，并逐条给出官方 440 行骨架的源码事实与 PyTorch、Megatron 两侧的分层关系。配套纯 CPU 的调度模拟与数值等价性验证，不做任何 GPU 实测。
- [TorchTitan ParallelDims 源码走读：同一批 rank 的多种 mesh 身份](./torch/parallel-dims-lab/parallel-dims-source-walkthrough.md)：结合本地可运行 `codes/` 实验与 pytest，解析 `ParallelDims` 如何从并行维度配置构造 `dataloading`/`loss`/`dense`/`sparse` 等 `DeviceMesh` 视图。
- [TorchTitan的并行执行与数值控制：从并行化顺序到FP8与梯度累积](./torch/torchtitan-runtime/readme.md)：走读 TorchTitan 的并行化应用顺序、混合精度/FP8 缩放与梯度累积语义。
- [DCP 分片与 HuggingFace SafeTensors 之间：NeMo AutoModel 分布式 checkpoint 的三层表示](./torch/automodel-dcp/readme.md)：解析 NeMo AutoModel 在 PyTorch DCP 分片、逻辑权重与 HuggingFace SafeTensors 之间的三层转换。
- [Axolotl 的多维并行：从 ParallelismConfig 的 DeviceMesh 到 FSDP2、TP 与 CP 的组合](./torch/axolotl-parallelism/readme.md)：从 `ParallelismConfig` 到 `DeviceMesh` 与通信组，梳理 Axolotl 中 FSDP2、TP、CP 的组合执行。
- [Axolotl 的 loss、优化器与恢复语义：CCE、Liger FLCE、Distributed Muon 与 FSDP2 checkpoint](./torch/axolotl-loss-optimizer/readme.md)：拆解 Axolotl 的内存高效交叉熵损失、Distributed Muon 优化器与 FSDP2 恢复语义。
- [把多条样本装进一个序列：NeMo AutoModel与Axolotl的sequence packing对照](./torch/sequence-packing/readme.md)：对照 NeMo AutoModel 与 Axolotl 的序列打包、位置编码/mask 隔离与 loss 归一化实现。
- [Megatron Bridge：HuggingFace 与 Megatron-Core 之间的并行感知权重转换](./torch/megatron-bridge/readme.md)：走读 Megatron Bridge 在 HuggingFace 与 Megatron-Core 异构并行切分之间的双向权重转换机制。
- [ms-swift的MCore Bridge与多维并行：从HF权重到Megatron执行](./torch/ms-swift-parallelism/readme.md)：解析 ms-swift 的 MCore Bridge 与多维并行配置如何把 HF 模型权重映射到 Megatron 执行图。
- [把MoE的通信藏进另一方向的计算：pith-train的算子层与DualPipeV执行](./torch/pith-train/readme.md)：走读 pith-train 的算子层抽象与 DualPipeV 双向流水线中 MoE 通信计算重叠实现。
- [VeOmni的序列长度均衡：动态batching、Ulysses与Group GEMM](./torch/veomni-dynamic-batching/readme.md)：解析 VeOmni 如何结合动态 batching、Ulysses 序列并行与 Group GEMM 平衡长短序列负载。
- [训练精度对齐的六个层级：对照对象、容差来源与各框架留下的调试接口](./torch/training-precision-alignment/readme.md)：系统梳理训练数值对齐的六个层级、误差容差来源及主流框架提供的调试与对齐接口。
- [The UltraScale Playbook（超大规模 GPU 集群训练操作手册）](./torch/ultra-scale-playbook/The%20UltraScale%20Playbook.md)：超大规模 LLM 训练中文完整手册，含总览与 Part 1–5，覆盖 DP/TP/SP/CP/PP/EP、5D 并行与 GPU 底层编程。
- [Smol 训练实战手册：打造世界级 LLM 的秘诀](./torch/smol-training-playbook/readme.md)：Hugging Face SmolLM 训练全流程实战手册中文版，涵盖数据配比、架构选型、稳定性与大规模集群训练经验。
- [MoE 训练终极手册](./torch/ultimate-moe-handbook/readme.md)：大规模混合专家模型训练中文手册，用实验数据拆解 MoE 架构、路由、负载均衡与千卡并行配置。
- [The vLLM MoE Playbook: A Practical Guide to TP, DP, PP and Expert Parallelism](./torch/vllm-moe-playbook/readme.md)：vLLM MoE 推理并行实践指南，覆盖 TP、DP、PP 与 EP 的部署权衡与调优，英文原文。
- [Pending Review] [手搓 Tensor Parallelism](./torch/tensor-parallelism/readme.md)：关于 Tensor Parallelism 的实现与实践。
- [NCCL 与 NVIDIA TOPO](./torch/nccl/readme.md)：NCCL 的入门与 NVIDIA 显卡的检测，同样刊载于[NCCL 与 NVIDIA TOPO](https://zhuanlan.zhihu.com/p/6160835906)。
- [NCCL and SGLang](./torch/nccl/readme_en.md)：NCCL 在 SGLang 中的应用，其实和中文内容非常接近，但是额外刊载了一些并行策略的内容。我应该不会修缮完成这个笔记，而是单独写笔记来记录并行策略。
- [PyTorch Distributed](./torch/torch-distributed/readme.md)：`torch.distributed` 的通讯实践， GIL 和 `all_reduce` 的细节。这一部分同样刊载在 [知乎：PyTorch 通讯实践](https://zhuanlan.zhihu.com/p/5853094319)。
- [[原创][深度][PyTorch] DDP系列第一篇：入门教程](https://zhuanlan.zhihu.com/p/178402798)：虽然我没学明白 DDP 的内容，我只是借此学习了下 GIL 和 ring all reduce，这一步刊载于 [torch-distributed 的后记](./torch/torch-distributed/readme.md#gil)。
- [nvidia-smi命令详解和一些高阶技巧介绍](https://www.yourmetaverse.cn/deep_learning/199/)：主要是一些网络拓扑，在我本机的结果记录在 [nccl 部分](./torch/nccl/readme.md#nvlink-查询)。

### Quantization

- [Give me BF16 or Give Me Death，当下量化方法的全面评测](https://zhuanlan.zhihu.com/p/5485556270)
- [AWQ：模型量化应当关注激活值](https://zhuanlan.zhihu.com/p/942485319)


## 开发指南

- [How to use docker](./engineer/how-to-use-docker/readme.md)：如何使用 docker 来管理开发环境。请注意，为了共同塑造良好的科研环境，避免有人用 baseline "在我的机器上能跑"来恶心别人，学习 docker 对任何人都是必不可少的。同样我们也有[英文版本](./engineer/how-to-use-docker/readme_en.md)和[知乎](https://zhuanlan.zhihu.com/p/1916764175230801287)。
- [配置清爽的开发环境](./engineer/uv/readme.md)：配置清爽的开发环境，同样刊载于[知乎：配置清爽的开发环境](https://zhuanlan.zhihu.com/p/23440683394)。
- [在 CI 上编译 jupyter notebook 并部署为文档](https://zhuanlan.zhihu.com/p/2382351079)


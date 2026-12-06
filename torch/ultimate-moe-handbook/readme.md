# MoE 训练终极手册

如何按设置逐项、用实验数据支撑每一个选择，大规模训练混合专家模型

<a id="banner"></a>

![MoE 训练终极手册：在 1,024 块 GPU 上的一个训练步](pics/figure-00.webp)

[本地交互图](pics/interactive.html#headline) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/headline-iso/index.html?title=0&theme=light)

**作者**：[Nouamane Tazi](https://huggingface.co/nouamanetazi), [Leandro von Werra](https://huggingface.co/lvwerra), [Thomas Wolf](https://huggingface.co/thomwolf)

**机构**：[Hugging Face](https://huggingface.co)

**发布时间**：2026 年 11 月 5 日

[中文版网页](https://leonyuhe.github.io/moe-handbook-zh/) · [中文翻译仓库](https://github.com/leonyuhe/moe-handbook-zh) · [本版所据源码](https://github.com/leonyuhe/moe-handbook-zh/tree/f4ce1efe9501478ceef5e7c9811dd1208bbaca8a)

> 在支持动态 WebP 的 Markdown 预览中，动图会自动播放。需要暂停、逐步查看或调节参数时，可用浏览器打开图下的“本地交互图”，离线也可使用。点击正文中的引文编号可阅读来源和摘录。

## 目录

<details>
<summary>展开目录</summary>

- [1. 引言](#s-1)
- [2. 环境准备与首次运行](#s-2)
  - [2.0 你需要准备什么](#s-2-0)
    - [命令所假定的集群](#s-2-0-the-cluster-the-commands-assume)
    - [只有一块 GPU 或没有 GPU 时如何阅读](#s-2-0-reading-with-one-gpu-or-none)
    - [在 Hugging Face Jobs 上租用节点](#s-2-0-renting-a-node-on-hugging-face-jobs)
  - [2.1 测试你的硬件](#s-2-1)
    - [检查每台节点](#s-2-1-check-each-node)
    - [准备诊断镜像](#s-2-1-prepare-the-diagnostic-image)
    - [测量你将要使用的集合通信](#s-2-1-measure-the-collective-you-will-use)
    - [为每种分配规模选择基线](#s-2-1-choose-a-baseline-for-each-allocation-size)
    - [检查训练期间的变化](#s-2-1-check-for-changes-during-training)
  - [2.2 构建你的镜像](#s-2-2)
    - [导入基础镜像](#s-2-2-import-the-base-image)
    - [验证 GPU 访问](#s-2-2-verify-gpu-access)
    - [加入 EFA 支持](#s-2-2-add-efa-support)
    - [验证网络路径](#s-2-2-verify-the-network-path)
  - [2.3 分词](#s-2-3)
    - [准备分词器](#s-2-3-prepare-the-tokenizer)
    - [检查一个小分片](#s-2-3-check-a-small-shard)
    - [提交分词任务](#s-2-3-submit-the-tokenization-job)
    - [把分片传给 Megatron](#s-2-3-pass-the-shards-to-megatron)
  - [2.4 稠密基线](#s-2-4)
    - [在单节点上启动](#s-2-4-launch-on-one-node)
    - [理解配置](#s-2-4-understand-the-configuration)
  - [2.5 你的第一个 MoE](#s-2-5)
    - [替换前馈层](#s-2-5-replace-the-feed-forward-layers)
    - [统计激活参数与总参数](#s-2-5-count-active-and-total-parameters)
    - [保留一份稠密参照](#s-2-5-keep-a-dense-reference)
- [3. MoE 训练剖析](#s-3)
  - [3.0 监控：只需开启一次](#s-3-0)
    - [要开启什么](#s-3-0-what-to-turn-on)
    - [需要时再采集什么](#s-3-0-what-to-capture-when-you-need-it)
  - [3.1 路由器打分：logits 如何变成权重](#s-3-1)
    - [门控函数](#s-3-1-gating-function)
    - [输出尺度](#s-3-1-output-scale)
    - [锐度](#s-3-1-sharpness)
    - [精度](#s-3-1-precision)
    - [观察要点](#section)
  - [3.2 路由策略：由谁选择，以及如何选择](#s-3-2)
    - [由谁选择](#s-3-2-who-selects)
    - [哈希层](#s-3-2-hash-layers)
    - [观察要点](#section-2)
  - [3.3 负载均衡](#s-3-3)
    - [不均衡的代价](#s-3-3-cost-of-imbalance)
    - [辅助损失](#s-3-3-aux-loss)
    - [作用范围](#s-3-3-scope)
    - [无损失偏置](#s-3-3-loss-free-bias)
    - [分位数](#s-3-3-quantile)
    - [观察要点](#section-3)
  - [3.4 专家：多少个、多大、是否共享](#s-3-4)
    - [数量与规模](#s-3-4-count-and-size)
    - [潜在 MoE](#s-3-4-latent-moe)
    - [共享专家](#s-3-4-shared-experts)
    - [可变计算量](#s-3-4-variable-compute)
    - [激活函数](#s-3-4-activation)
    - [观察要点](#section-4)
  - [3.5 模块布局](#s-3-5)
    - [稠密层](#s-3-5-dense-layers)
    - [模块接线](#s-3-5-block-wiring)
    - [观察要点](#section-5)
  - [3.6 训练：起点、优化器与稳定性](#s-3-6)
    - [Upcycling（专家升级复用）](#s-3-6-upcycling)
    - [优化器](#s-3-6-optimizer)
    - [多 token 预测（MTP）](#s-3-6-mtp)
    - [稳定性](#s-3-6-stability)
    - [观察要点](#section-6)
  - [3.7 系统层面：时间花在哪里，如何拿回来](#s-3-7)
    - [性能分析](#s-3-7-profiling)
    - [互连](#s-3-7-interconnect)
    - [重叠](#s-3-7-overlap)
    - [显存](#s-3-7-memory)
    - [分组受限路由](#s-3-7-group-limited-routing)
    - [容量与副本](#s-3-7-capacity-and-replicas)
    - [精度](#s-3-7-precision)
    - [观察要点](#section-7)
- [4. 从训练到推理服务](#s-4)
  - [用不同的 k 提供服务](#s-4-serving-a-different-k)
  - [低位宽专家](#s-4-low-bit-experts)
  - [推理服务中的专家并行](#s-4-expert-parallelism-at-serving)
  - [注意力与 FFN 解耦](#s-4-attention-ffn-disaggregation)
  - [RL 路由](#s-4-rl-routing)
- [5. 结论](#s-5)
  - [致谢](#s-5-acknowledgements)
- [附录](#s-a)
  - [A.1 监控详解](#s-a-1)
    - [路由器统计](#s-a-1-router-stats)
    - [路由诊断](#s-a-1-routing-diagnostics)
    - [专家激活](#s-a-1-expert-activations)
    - [运行健康状况](#s-a-1-run-health)
  - [A.2 调试索引](#s-a-2)
    - [阅读索引](#s-a-2-read-the-index)
- [参考文献](#references)
- [引文注释](#source-notes)

</details>

<a id="s-1"></a>

## 1. 引言

前沿模型走的是稀疏路线。<sup>[旁注1](#aside-1)</sup>在 [Artificial Analysis 榜单](https://artificialanalysis.ai/models/open-source)上，得分最高的 20 个开放权重模型中有 18 个是混合专家模型（两个例外是排在第十二和第十三位的 Nanbeige4.3-33B 与 Qwen3.8 27B，它们是稠密模型）<sup>[1](#note-aa-open-top)</sup>。它们涵盖了五家领先实验室各自的头名模型：DeepSeek V4.1 Flash 1017、GLM-5.3、MiMo-V2.6-Pro、Ling 3.1 Flash 1019 与 MiniMax-M3.1-Flash<sup>[1](#note-aa-open-top)</sup>。

<a id="aside-1"></a>

> **旁注 1**　阅读时间：1-2 天。为获得最佳阅读体验，建议不要使用手机。

![Dense or MoE: which do the strongest open-weights models use?](pics/figure-01.webp)

图 1.1 · [本地交互图](pics/interactive.html#active-vs-release) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=active-vs-release)

MoE 的价值在于它如何支配用于推理的算力。每个 token 只经过其中少数几个专家，因此模型可以容纳比单个 token 实际用到的多得多的参数：你在第 2 章要训练的那个小型 MoE 有 6.86B 参数，其中每个 token 激活 1.22B。把这笔推理上的节省转化为更快的训练，才是难点所在。

我们此前关于训练的深度文章《[Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook)》覆盖了稠密模型的训练，但只略微涉及 MoE 设计。由于那本书的主角 SmolLM3 是稠密 transformer，它的训练不需要 MoE 特有的技术，比如[专家并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=expert_parallelism)。不过，我们仍在 playbook 的“Going Sparse: MoE”一节中扫过 MoE，以覆盖其高层设计选择：稀疏度、粒度、共享专家与负载均衡。那一节列出了分布式 MoE 训练之所以复杂的主要原因：专家放置、负载均衡与全对全通信，但没有深入具体细节<sup>[2](#note-stp-dense)</sup>。本手册就从这份清单开始。

从稠密模型走到 MoE，会多出三个需要应对的挑战：一个决定每个 token 使用哪些专家的路由器，一份必须在各专家之间保持均衡的负载，以及当专家被拆分到不同 GPU 上之后、每个 MoE 层都要在那些 GPU 之间进行的[token 交换](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/token_dispatcher.py#L708-L727)。每个方面都带来稠密训练从未有过的设置，也带来新的失败方式。后续各章会逐项拆开这些设置、详细考察，配有可直接运行的代码，并且在多数情况下给出我们自己在集群实验中得到的直接结果与数据。

一次走偏的训练只会给你一个症状，而不会给出背后的原因。下面这张地图是一个高层视图，帮你回到源头：从训练如何失败入手，找到异常行为的最早信号（矿井里的金丝雀），再去读正文中解释可能原因的那一部分。你可以把它放在手边，留到某次训练真的出问题的那天用。

![Your run](pics/figure-02.webp)

图 1.2 · [本地交互图](pics/interactive.html#triage-flowchart) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=triage-flowchart)

开始之前，先简要说明目标读者。这本手册是写给谁的？如果你曾在 GPU 集群上训练过稠密模型、接下来想训练 MoE，它会让你有所收获。第 2 章会准备好你需要的东西，并让你在单个节点上训练那个小型 MoE。如果你更好奇 MoE 如何运作、前沿模型做了哪些选择，而不是亲手跑一个，可以直接跳到第 3 章“MoE 训练剖析”。

![Each chapter, and what it leaves you with](pics/figure-03.webp)

图 1.3 · [本地交互图](pics/interactive.html#roadmap-strip) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=roadmap-strip)

一旦专家分布到不同的 GPU 上，每个 MoE 层都要在它们之间交换 token，这是稠密训练从未用过的通信模式。在改动模型哪怕一行代码之前，你能确信集群的链路扛得住这种模式吗？

<a id="s-2"></a>

## 2. 环境准备与首次运行

<a id="s-2-0"></a>

### 2.0 你需要准备什么

本章的每条命令都针对同一种机器编写，以便所有人都运行相同的环境：一个由八卡节点组成的 Slurm 集群。本节介绍这套环境、在只有一块 GPU 或完全没有 GPU 的情况下你能跟上本文多少内容，以及如何在 Hugging Face Jobs 上租用一台八卡节点。如果你的机器与此不同，你仍然可以跟着这些解释走，并自行调整命令。

<a id="s-2-0-the-cluster-the-commands-assume"></a>

#### 命令所假定的集群

这些命令假定集群是 [Slurm](https://slurm.schedmd.com/) 集群，其 GPU 节点各有八块 GPU。容器通过 [Enroot](https://github.com/NVIDIA/enroot) 和 [Pyxis](https://github.com/NVIDIA/pyxis) 启动，二者让 `srun` 能在镜像内启动任务。<sup>[3](#note-pyxis-readme),[4](#note-enroot-readme)</sup> [2.1](#s-2-1) 中的逐节点就绪检查使用 NVIDIA 的 [DCGM 诊断](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)。我们的运行使用通过 Elastic Fabric Adapter（EFA）互连的 AWS P5 节点，每个节点有八块 80 GB 的 H100 GPU。

本章的大部分内容都能在单台节点上完成。稠密基线和第一个 MoE 各自申请一台配有八块约 80 GB GPU 的节点。只有网络检查需要更多节点：[2.1](#s-2-1) 中的全对全通信测试在 2 台、4 台和 8 台节点上运行，[2.2](#s-2-2) 中的 EFA 镜像则在两台节点上验证。

软件来自两个锁定版本的来源。第一个是 [NGC PyTorch](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) 镜像 `26.06-py3`，[2.2](#s-2-2) 会导入它，并用集群的网络库对其进行扩展。第二个是 [Megatron](https://github.com/NVIDIA/Megatron-LM) 检出，位于 commit `d6316eb45`，你将它挂载进容器，而不是构建进镜像。你还需要一个 CPU worker 和 GPU 节点都能读取的文件系统，因为 [2.3](#s-2-3) 会在 CPU 分区上对数据分词，而训练任务从那里读取结果。

<a id="s-2-0-reading-with-one-gpu-or-none"></a>

#### 只有一块 GPU 或没有 GPU 时如何阅读

没有集群，你也能读到本文的大部分内容。第 3 章把 MoE 层拆开来讲：每个部件做什么、前沿模型为它选了哪些方案，以及每个选择背后的证据。你可以从头读到尾而不运行任何东西，并把这些 flag 留到有硬件时再用。第 4 章把这些同样的选择延伸到预训练之后，进入推理服务与强化学习。

在本章中，[2.3](#s-2-3) 的分词在 CPU 上运行。它的小样本无需 Slurm，在单台机器上即可运行，因此你可以生成并检查训练任务所读取的同一批文件。[2.4](#s-2-4) 和 [2.5](#s-2-5) 中的训练配方假定有八块约 80 GB 的 GPU，且 MoE 将专家分散到全部八块上。如果 GPU 更少，就把它们当作方法说明来读：两次运行之间哪些保持不变、专家宽度如何选择，以及要比较什么。[2.1](#s-2-1) 中的全对全通信测试和 [2.2](#s-2-2) 中的 EFA 配置需要多台节点才能按原样运行。

<a id="s-2-0-renting-a-node-on-hugging-face-jobs"></a>

#### 在 Hugging Face Jobs 上租用节点

如果你不想自己拥有硬件，又想运行单节点部分，[Hugging Face Jobs](https://huggingface.co/docs/hub/jobs) 可以在 Hugging Face 的机器上运行一个 Docker 镜像和一条命令，按分钟计费。任何信用余额为正的用户或组织都可以使用，PRO、Team 或 Enterprise 订阅的月度额度可用于支付任务费用。<sup>[5](#note-hf-jobs-pricing)</sup> `hf jobs hardware` 列出的最大硬件选项有八块 GPU，数量与 [2.4](#s-2-4) 和 [2.5](#s-2-5) 所用相当；例如 `h200x8` 搭载八块各 141 GB 的 H200。<sup>[6](#note-hf-jobs-hardware)</sup>

一个任务由来自 Docker Hub 或 Hugging Face Space 的 Docker 镜像、一条命令和一个硬件选项定义，因此要在那里运行本章内容，需要把 [2.2](#s-2-2) 中的镜像打包成 Docker 镜像，并用 Jobs 命令替换 Slurm 启动器。除非你设置不同的超时时间，任务会在 30 分钟后停止。<sup>[7](#note-hf-jobs-guide)</sup> 第一条命令只用于确认任务能看到全部八块 GPU：

```bash
hf jobs run --flavor h200x8 --timeout 10m \
    pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
    python -c "import torch; print(torch.cuda.device_count())"
```

无论你是在自己的集群上还是在租来的节点上运行这些配方，你拿到的机器都可能达不到规格书上的表现。如果某块 GPU 或某条链路在悄悄降性能，你会怎样发现？

<a id="s-2-1"></a>

### 2.1 测试你的硬件

在开始调优模型之前，先弄清这些机器能做什么。使用 [Megatron](https://github.com/NVIDIA/Megatron-LM) 的 `alltoall` 分发器时，每个 MoE 层把 token 发送到持有其专家的 GPU，再通过另一次全对全通信取回结果。因此 GPU 之间的链路本身就是你需要测试的一部分：仅有健康的[全规约（all-reduce）](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=reduce_%26_allreduce)结果，并不能说明这些 token 交换会有多快。

在你的任务分配内、启动训练之前运行下面的检查。使用 [Pyxis](https://github.com/NVIDIA/pyxis) 时，`srun --container-image` 会启动一个容器；下一节说明如何准备训练镜像。<sup>[3](#note-pyxis-readme)</sup>

<a id="s-2-1-check-each-node"></a>

#### 检查每台节点

先对每个已分配的节点做一次就绪检查。NVIDIA 的 [DCGM](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html) 提供多个诊断级别，其中级别 1 用于就绪检查，更高级别会增加有助于排查故障的测试。下面的命令在每个节点上运行一个任务，这样你可以在启动训练前逐个查看结果。<sup>[8](#note-dcgm-levels)</sup>

```bash
NNODES=$SLURM_JOB_NUM_NODES
srun --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
    dcgmi diag -r 1 --fail-early
```

如果每台节点都通过，就继续做通信测试。如果有节点未通过，保留其诊断输出，并在继续之前排查。例如，一次级别 2 诊断在我们某台节点的三块 GPU 上报告了温度违规，同时 PCIe 与显存测试失败。

更长的诊断应放在单独的维护窗口中进行。NVIDIA 将 Level 3 与 Level 4 描述为管理员的事后剖析测试，而 Level 1 是一项就绪性检查。<sup>[8](#note-dcgm-levels)</sup>

<a id="s-2-1-prepare-the-diagnostic-image"></a>

#### 准备诊断镜像

如果你的集群已经提供了 `nccl-tests` 镜像，就把 `NCCL_TESTS_IMAGE` 设为它的路径。否则，在带 EFA 的 AWS 上，你可以导入由 [AWS NCCL test recipes](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/nccl-tests) 维护的公共镜像。请选择一个位于已分配节点可访问的文件系统上的目标位置：<sup>[9](#note-aws-nccl-image)</sup>

```bash
NCCL_TESTS_IMAGE=/shared/images/nccl-tests.sqsh
mkdir -p "$(dirname "$NCCL_TESTS_IMAGE")"
enroot import -o "$NCCL_TESTS_IMAGE" \
    'docker://public.ecr.aws#hpc-cloud/nccl-tests:latest'
```

把导入的 SquashFS 文件与基线一起保存，因为再次导入 `latest` 可能得到不同的镜像。若要重复导入，请从 AWS recipe 中选择一个带版本号的 tag 来替代 `latest`。<sup>[10](#note-enroot-import),[9](#note-aws-nccl-image)</sup>

如果你需要自行构建镜像，AWS recipe 还提供了 Dockerfile。若使用其他网络架构，请使用其支持的 CUDA、[NCCL](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=nccl)、MPI 与网络插件栈；NVIDIA 的 [nccl-tests 构建说明](https://github.com/NVIDIA/nccl-tests#build)解释了如何选择这些库路径。多节点测试要求以 `MPI=1` 构建。下面的基准测试假定 MPI 可以通过 Slurm 的 PMIx 集成启动，因此请让镜像与集群的 MPI 配置相匹配。<sup>[11](#note-nccl-tests-build)</sup>

<a id="s-2-1-measure-the-collective-you-will-use"></a>

#### 测量你将要使用的集合通信

节点通过检查后，测量整个分配范围内的全对全通信带宽。下面的命令为每块 GPU 启动一个 rank，并在每个 rank 上交换 8 GiB 缓冲区，与我们基线所用的大消息测试一致。使用上面准备好的 `NCCL_TESTS_IMAGE` 路径；如果你的镜像把 `nccl-tests` 装在别处，请相应调整可执行文件路径。

```bash
srun --nodes="$NNODES" --ntasks="$((8 * NNODES))" \
    --ntasks-per-node=8 --gres=gpu:8 --mpi=pmix --cpu-bind=none \
    --container-image="$NCCL_TESTS_IMAGE" --no-container-mount-home \
    /opt/nccl-tests/build/alltoall_perf \
    -b 8G -e 8G -g 1 -c 1 -n 20
```

读取结果之前，先检查 rank 列表：两个各含 8 块 GPU 的节点构成的分配应列出 16 个 rank。然后查看所测尺寸对应的 `busbw` 与 `#wrong` 列。下面是我们双节点基线的 out-of-place 结果，其余列已省略：

```text
size (B)      busbw (GB/s)    #wrong
8589934592    77.14           0
```

`#wrong` 中的 0 表示该结果的正确性检查通过。该带宽可作为后续具有相同节点数、每节点 GPU 数与测试设置的分配的参考。把节点列表与它一起保存，这样之后出现慢结果时，可以追溯到涉及的机器。在另一次双节点分配中，设置了 NCCL 调优变量后运行，相同的消息大小达到 39.84 GB/s，因此请记录每个基线是由哪些节点和哪些设置产生的。

全规约（all-reduce）作为对比仍然有用，但两种集合通信在同一批机器上的表现可能差别很大。那次较慢的双节点测试中，all-reduce 达到 398.52 GB/s，而全对全通信结果为 39.84 GB/s。对于要在这些节点之间交换 token 的 MoE，第二次测量才是检验相关通信模式的那一项。

<a id="s-2-1-choose-a-baseline-for-each-allocation-size"></a>

#### 为每种分配规模选择基线

随着节点增加，越来越多的全对全交换要经过节点间网络。我们的多节点扫描说明了基线为何必须取决于节点数：双节点时达到 77.14 GB/s，四节点时 39.25 GB/s，八节点时 30.91 GB/s。将每次分配与相同节点数下的基线比较，并使用相同的消息大小和相同的结果列。

在选择参考值之前，先在已知良好的配置上重复该检查，并保持硬件、软件与测试设置不变。用由此得到的范围来判断新的分配是否已可用于训练。一个实用的起始策略是要求达到基线带宽的 90%，并通过正确性检查。按上面的双节点结果，带宽阈值约为 69 GB/s。请根据你集群观测到的波动性调整该阈值。例如，固定的 33 GB/s 阈值会接受那个较慢的双节点结果，却会拒绝八节点扫描的结果。

在排查某次较慢的分配时，保持该基线不变。如果你还想尝试 NCCL 调优变量，请在相同的节点上以相同的测试参数比较不同设置。我们的默认运行与调优运行使用了不同的节点对，因此它们的带宽差异无法说明这些变量起了什么作用。

<a id="s-2-1-check-for-changes-during-training"></a>

#### 检查训练期间的变化

若要在训练期间定期做硬件检查，可使用 Megatron 的 `--gpu-sniff-test-interval <n>`。它会在训练开始前以及每 `n` 次迭代运行（[`training.py#L4850-L4852`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L4850-L4852)、[`training.py#L4484-L4489`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L4484-L4489)），其中包含一次在专家并行组上的全对全通信（[`gpu_sniff_test.py#L5-L21`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/gpu_sniff_test.py#L5-L21)）。当出现变慢时，它的离群值告警会指出需要排查的 rank（[`gpu_sniff_test.py#L104-L118`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/gpu_sniff_test.py#L104-L118)）。

诊断镜像已经让你测试了 GPU 及其链路。你的训练镜像需要访问相同的硬件，因此接下来要准备它，并检查它的网络库。

<a id="s-2-2"></a>

### 2.2 构建你的镜像

训练环境有两个部分需要处理正确：运行 GPU 计算的库，以及跨节点连接这些 GPU 的网络库。第一部分我们从 NVIDIA PyTorch 容器开始，然后加入集群所需的网络支持。把 [Megatron](https://github.com/NVIDIA/Megatron-LM) 放在单独的 checkout 中，可以让你在保留同一镜像的同时修改训练代码。

这里的示例使用 [Enroot](https://github.com/NVIDIA/enroot) 与 [Pyxis](https://github.com/NVIDIA/pyxis)，运行在 [Slurm](https://slurm.schedmd.com/) 之上。基础镜像是 [NGC PyTorch](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) `26.06-py3`；与网络相关的说明适用于我们带 EFA 的 AWS P5 节点。在其他集群上，请为镜像的这一部分使用其支持的网络栈。<sup>[3](#note-pyxis-readme),[4](#note-enroot-readme)</sup>

<a id="s-2-2-import-the-base-image"></a>

#### 导入基础镜像

Enroot 会把容器镜像导入为一个 SquashFS 文件，Pyxis 可以通过 `srun` 启动它。选择一个从计算节点可访问的输出路径，然后导入基础镜像：<sup>[4](#note-enroot-readme)</sup>

```bash
IMAGE=/path/to/images/pytorch-26.06.sqsh
enroot import -o "$IMAGE" docker://nvcr.io#nvidia/pytorch:26.06-py3
```

把 Megatron 的代码检出放在该镜像之外，在启动训练时再挂载进容器。本文中的各项 flag 针对的是 commit `d6316eb45`；显式检出该 commit，能让对照示例阅读的代码与实际运行的代码保持一致。来源注释中列出了每次测量所用的镜像与 commit。

把这个代码检出，以及后续的数据与分词器，放在 CPU worker 与 GPU 节点都能读取的文件系统上。在下面的命令中，`SHARED_ROOT` 就是该目录，`PROJECT_DIR` 是你的项目目录，[配套脚本](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139)克隆在其 `scripts/` 文件夹下。

```bash
export SHARED_ROOT=/path/to/shared/work
export PROJECT_DIR="$SHARED_ROOT/moe-blogpost"
git clone https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139.git "$PROJECT_DIR/scripts"
git clone https://github.com/NVIDIA/Megatron-LM.git "$SHARED_ROOT/Megatron-LM"
cd "$SHARED_ROOT/Megatron-LM"
git checkout d6316eb45bf1bfbb6f1f848c0b56e55166564d80
```

<a id="s-2-2-verify-gpu-access"></a>

#### 验证 GPU 访问

在加入集群的网络库之前，先确认基础镜像能够导入 PyTorch 与 [Transformer Engine](https://github.com/NVIDIA/TransformerEngine)，并能看到 GPU。在一个已分配的八 GPU 节点内运行下面的命令，使用上文中的 `IMAGE` 路径：

```bash
srun --nodes=1 --ntasks=1 --gres=gpu:8 \
    --container-image="$IMAGE" --no-container-mount-home \
    python -c '
import torch, transformer_engine
print("torch", torch.__version__)
print("transformer_engine", transformer_engine.__version__)
print("device_count", torch.cuda.device_count())
x = torch.randn(8).cuda().sum()
print("cuda sum ok", x.item())
'
```

原始镜像报告了以下版本与设备数量。命令的最后一行还会打印一个在 GPU 上计算的和，因此在继续之前，要连同导入结果一起检查该结果。

```text
torch 2.13.0a0+8145d630e8.nv26.06
transformer_engine 2.16.0+4220403e
device_count 8
```

CUDA 的结果用于检查本节点内 GPU 上的执行。对于跨节点的 EFA 通信，还需按下文所述加入网络插件及其依赖。

<a id="s-2-2-add-efa-support"></a>

#### 加入 EFA 支持

在我们的 AWS 节点上，网络层由 EFA 用户态库，以及针对镜像内的 NCCL 编译的 `aws-ofi-nccl` 插件组成。该次构建使用了 EFA installer `1.49.0` 与 `aws-ofi-nccl` `v1.19.2`。请在你的构建配方中把这两个版本与基础镜像一并记录。

[EFA 镜像构建脚本](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-build_efa_image-sh)会从基础镜像创建一个可写的 Enroot 容器，用 `--skip-kmod` 安装 EFA 用户态库，并针对镜像的 NCCL 编译该插件。随后它导出一个新的 SquashFS 镜像并删除临时容器。在一个已分配、具备 Enroot 与 GPU 访问的计算节点上运行它，并选择一个新输出路径：

```bash
EFA_IMAGE=/path/to/images/pytorch-26.06-efa.sqsh
bash "$PROJECT_DIR/scripts/build_efa_image.sh" "$IMAGE" "$EFA_IMAGE"
```

在后续的训练启动中，把 `EFA_IMAGE` 用作 `--container-image` 的路径。该脚本准备好网络层；请在使用该镜像时保留下面的环境设置，使任务能够找到并选中所需的库。

这里的库路径指向安装在容器内的副本，`NCCL_NET_PLUGIN=ofi` 按名称选择插件。在我们的环境中，把文件系统路径作为插件值传入，会让 NCCL 构造出无效的库名。

```bash
export LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH:-}
export NCCL_NET_PLUGIN=ofi
export FI_PROVIDER=efa
export FI_EFA_USE_DEVICE_RDMA=1
export NCCL_SOCKET_IFNAME='^lo,docker0,veth_def_agent'
export NCCL_DEBUG=INFO
```

排除 socket 接口是为处理 NCCL 建立通信时所用的初始连接。在我们的节点上，NCCL 选中了 `veth_def_agent`，尝试连接其链路本地地址，并以 `Connection refused` 失败。排除该接口后，启动得以继续。复用之前，请按你集群的接口调整该排除列表。

<a id="s-2-2-verify-the-network-path"></a>

#### 验证网络路径

在首次多节点训练启动时，先检查 NCCL 初始化日志，再解读训练性能。这一步是从训练镜像本身检查网络路径。对于本文所述的 EFA 镜像，要寻找的是这一行：

```text
NCCL INFO Using network Libfabric
```

如果你看到的是 `Using network Socket`，则阅读紧邻其上方的插件加载消息。无效的插件名或缺失的库版本都可能让 NCCL 继续使用 socket。例如，`EFA_1.4` 报错表示存在缺失的库版本，需先解决再重试。

日志确认了任务选用了哪种传输方式；测量其带宽仍是另一项独立检查。把训练镜像与网络设置，连同 [2.1](#s-2-1) 的诊断结果一并记录，并在比较二者性能时明确区分这两个环境。

硬件已检查、镜像已准备就绪，接下来可以进入第一次训练运行。它从数据开始：把原始文本转换为 token 序列，并按 Megatron 期望的格式存储。

<a id="s-2-3"></a>

### 2.3 分词

[Megatron](https://github.com/NVIDIA/Megatron-LM) 从成对的索引文件读取训练文本。`.bin` 文件存储 token ID，`.idx` 文件则告诉加载器每个序列的起止位置。这些文件只需准备一次，稠密与 MoE 运行就能读取相同的 token，因此更换模型不会同时更换数据。

我们将使用 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 与 [Llama 3.2 tokenizer](https://huggingface.co/meta-llama/Llama-3.2-1B)。[Datatrove](https://github.com/huggingface/datatrove) 的 `MegatronDocumentTokenizer` 直接写出该格式；剩下的工作是选择输出目录、检查一个小样本，然后提交规模更大的分词任务。

![图 2.3.1：两个示例文档以 token ID 形式存储，各自以一个文档结束 token 结尾](pics/figure-04.webp)

<b>图 2.3.1</b>：两个示例文档以 token ID 形式存储，各自以一个文档结束 token 结尾

<a id="s-2-3-prepare-the-tokenizer"></a>

#### 准备分词器

将数据和分词器保存在 `SHARED_ROOT` 下，即 [2.2](#s-2-2) 中的共享目录。该[分词脚本](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-tokenize_first_run-py)会在本地运行以处理样本，并为更大的任务提交一个 [Slurm](https://slurm.schedmd.com/) 数组任务。

```bash
export TOKENIZER_DIR="$SHARED_ROOT/tokenizer"
python3.11 -m venv "$SHARED_ROOT/tokenize-venv"
source "$SHARED_ROOT/tokenize-venv/bin/activate"
python -m pip install \
    'datatrove @ git+https://github.com/huggingface/datatrove.git@2c895af7a95010a96fa53e2dc77cc0ce92799e3f' \
    pyarrow tokenizers huggingface_hub
```

原始分词器仓库 `meta-llama/Llama-3.2-1B` 需要访问审批。如果你的账号已有访问权限，运行 `hf auth login`，并在下载命令中使用该仓库。否则，`unsloth/Llama-3.2-1B` 提供了一份无需门控的副本：我们的对比发现两者词表和 token ID 一致。分词与训练都会读取同一份已下载的分词器文件。<sup>[12](#note-hub-gated)</sup>

```bash
TOKENIZER_REPO=unsloth/Llama-3.2-1B
hf download "$TOKENIZER_REPO" \
    --include 'tokenizer*' --include 'special_tokens_map.json' --include 'config.json' \
    --local-dir "$TOKENIZER_DIR"
```

Datatrove 从该目录读取 `tokenizer.json`，并在每个文档之后追加 `<|end_of_text|>`。Megatron 随后通过 `--tokenizer-model` 接收该目录，同时也由此获得分词器的配置。

<a id="s-2-3-check-a-small-shard"></a>

#### 检查一个小分片

在提交完整数组之前，先在 CPU 计算节点上对一个小样本分词。该命令最多读取 1,000 个文档并全部保留，结果写入一个独立目录，因此样本不会被误当作训练语料。

```bash
python "$PROJECT_DIR/scripts/tokenize_first_run.py" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.json" \
    --output "$SHARED_ROOT/data-smoke" --limit 1000
```

输出前缀为 `fineweb-edu_00000_tokens`。在 [2.2](#s-2-2) 的训练镜像内，用 Megatron 自带的读取器检查它，并申请一个 [Pyxis](https://github.com/NVIDIA/pyxis) 能够启动容器的分配。先停用分词环境，以免其中的 Python 覆盖镜像的解释器。在 EFA 环境中把 `TRAIN_IMAGE` 设为 `EFA_IMAGE`，或设为为你的集群准备好的训练镜像。

```bash
deactivate
export TRAIN_IMAGE="$EFA_IMAGE"
export MEGATRON_PATH="$SHARED_ROOT/Megatron-LM"
srun --nodes=1 --ntasks=1 \
    --container-image="$TRAIN_IMAGE" \
    --container-mounts="$SHARED_ROOT:$SHARED_ROOT" \
    --container-workdir="$MEGATRON_PATH" --no-container-mount-home \
    env PYTHONPATH="$MEGATRON_PATH" python -c '
import sys
from megatron.core.datasets.indexed_dataset import IndexedDataset
data = IndexedDataset(sys.argv[1])
assert len(data) > 0
print("sequences", len(data))
for i in range(min(3, len(data))):
    tokens = data[i]
    assert len(tokens) and tokens[-1] == 128001
    print("length", len(tokens), "last token", int(tokens[-1]))
' "$SHARED_ROOT/data-smoke/fineweb-edu_00000_tokens"
```

对每个被检查的序列，你应当看到非零的序列计数以及 `last token 128001`。这个末尾 token 就是我们要求分词器追加的文档边界。通过 Megatron 读取该分片还验证了一点：在 GPU 训练开始之前，Megatron 能够解析索引并从 token 文件中读出前若干序列。

<a id="s-2-3-submit-the-tokenization-job"></a>

#### 提交分词任务

样本用于检查文件格式；更大的任务则准备一份语料，供训练规模扩大时复用。在登录节点上、激活同一虚拟环境后提交它。将 `CPU_PARTITION` 设为你集群的 CPU 分区；若调度器要求，再添加 `--qos`。该脚本为每个任务申请 12 个 CPU 和 24 GB 内存，且虚拟环境必须在这些工作节点上的同一路径可访问。

```bash
source "$SHARED_ROOT/tokenize-venv/bin/activate"
export OUT_DIR="$SHARED_ROOT/data/fineweb-edu"
CPU_PARTITION=your_cpu_partition
python "$PROJECT_DIR/scripts/tokenize_first_run.py" \
    --tokenizer "$TOKENIZER_DIR/tokenizer.json" --output "$OUT_DIR" \
    --tasks 100 --limit -1 --sample-rate 0.074 --partition "$CPU_PARTITION"
```

Datatrove 会打印所提交的任务 ID。用该 ID 执行 `squeue -j <job-id>` 来跟踪该数组任务，并在重新运行同一命令之前检查 `$OUT_DIR/logs` 下失败的任务。

每个任务读取一部分输入文件，并在分词之前随机保留 7.4% 的文档。由于文档长度各不相同，该比例并不固定输出中的 token 数量。重启被中断的任务时，任务数、采样率和输出目录都保持不变。Datatrove 依据日志目录下的完成标记跳过已完成的任务。<sup>[13](#note-datatrove-skip)</sup>

<a id="s-2-3-pass-the-shards-to-megatron"></a>

#### 把分片传给 Megatron

在构建训练清单之前，等待该数组任务完成。下面的检查要求 100 个任务完成标记与预期的分片配对全部就位，并把分片前缀写入 `data-args.txt`，每行一个。每个前缀同时指向两个文件，因此清单中既不应出现 `.bin`，也不应出现 `.idx`。

```bash
export DATA_ARGS="$OUT_DIR/data-args.txt"
python - <<'PY'
import os
from pathlib import Path
root = Path(os.environ["OUT_DIR"])
prefixes = [root / f"fineweb-edu_{rank:05d}_tokens" for rank in range(100)]
for rank, prefix in enumerate(prefixes):
    assert (root / "logs/completions" / f"{rank:05d}").is_file(), rank
    for suffix in (".bin", ".idx"):
        path = Path(str(prefix) + suffix)
        assert path.is_file() and path.stat().st_size > 0, path
Path(os.environ["DATA_ARGS"]).write_text("\n".join(map(str, prefixes)) + "\n")
print(f"wrote {len(prefixes)} prefixes")
PY
deactivate
```

训练将通过 `--data-args-path` 读取该文件。该选项提供的列表与 `--data-path` 相同，但能让一长串分片不出现在启动命令里。启动器还会把 `--data-cache-path` 设为 Megatron 样本索引的持久目录，使后续采用相同数据集配置的运行可以复用这些索引。

在最初的几次运行中，我们使用 `--split 100,0,0`，把数据分配给训练。在把该次运行用于比较模型质量之前，先预留一个留出的划分。

有了可读取的数据集和指向其分片的清单，你就可以启动稠密基线了。它的损失、梯度范数和单步耗时将在我们引入专家之前建立起一个参照。

<a id="s-2-4"></a>

### 2.4 稠密基线

当 MoE 的行为不符合预期时，一次稠密运行能给你一个具体的对照对象。两个模型将使用相同的数据、批大小和优化器，因此可以先拿更简单的模型来核查损失尖峰或变慢的单步。这条基线还会在路由登场之前，把训练镜像与数据加载器放在一起跑通。

该模型有 16 个 transformer 层，隐藏维度为 2,048，前馈网络宽度为 8,192。词表大小为 128,256，因此模型包含约 12.2 亿参数。本配方面向单节点、8 块 GPU，每块显存约 80 GB。我们将为 MoE 复用同一个启动脚本。

<a id="s-2-4-launch-on-one-node"></a>

#### 在单节点上启动

我们将使用 [Trackio](https://huggingface.co/docs/trackio) 记录训练指标。Trackio 是 Hugging Face 推出的轻量级开源实验追踪器。它的 API 与 `wandb` 保持一致，因此对已有代码来说，通常只需要改成 `import trackio as wandb`。运行记录会写入归你所有的本地数据库，你既可以在本地仪表盘中浏览，也可以把它们同步到 Hugging Face Space，与团队共享实时曲线，无需账号或付费方案。<sup>[14](#note-trackio-readme)</sup>

首先，在训练镜像内部，于共享存储上创建一个 Python 环境。该环境继承镜像中的 GPU 库，并加入固定版本的追踪包：

```bash
srun --nodes=1 --ntasks=1 \
    --container-image="$TRAIN_IMAGE" \
    --container-mounts="$SHARED_ROOT:$SHARED_ROOT" --no-container-mount-home \
    bash -c 'python -m venv --system-site-packages "$1/train-venv" &&
        "$1/train-venv/bin/python" -m pip install "trackio==0.42.0"' _ "$SHARED_ROOT"
export TRACKIO_PROJECT=moe-first-run
```

启动器使用 [Trackio 入口点](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-pretrain_trackio-py)，把 [Megatron](https://github.com/NVIDIA/Megatron-LM) 的标量指标记录到每个任务对应的一条运行记录中。两条运行记录共享上面的项目，其数据存放在 `$SHARED_ROOT/trackio` 下。适配器使用 Megatron 已有的标量日志钩子，因此 `--log-memory-to-tensorboard` 之类的 flag 决定了哪些指标会进入 Trackio。

[首次运行脚本](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-first_run-sbatch)把训练 flag 归入 Bash 数组。它使用前面几节准备好的训练镜像、固定版本的 Megatron 代码检出、分词器目录和数据清单。让挂载路径保持在 `SHARED_ROOT` 之下，并把 `TRAIN_IMAGE` 设为已准备好的 SquashFS 镜像。

在共享的博客代码检出目录中，把稠密任务提交到你的 GPU 分区。提交任务时，保持 [2.3](#s-2-3) 中的变量处于导出状态。脚本会把镜像路径、Megatron commit 和数据清单随其输出一并记录。

```bash
cd "$PROJECT_DIR"
GPU_PARTITION=your_gpu_partition
sbatch --partition="$GPU_PARTITION" scripts/first_run.sbatch dense
```

[Slurm](https://slurm.schedmd.com/) 会预留一个 8 卡节点。在该节点内部，单个 `srun` 任务启动 `torchrun`，后者为每块 GPU 启动一个训练进程。运行输出位于 `$SHARED_ROOT/runs/dense-<job-id>`，训练日志位于提交目录下的 `first-run-<job-id>.out`。

首次运行在 120 次迭代后停止。本次环境检查中关闭了检查点保存与验证。进入 MoE 部分时请保留日志和 Trackio 数据；它们是下一节的参照。

要查看曲线，请在一台能读取该保存目录的机器上启动仪表盘，并先在这台机器上安装 `trackio==0.42.0`。在项目中选择稠密与 MoE 的运行记录进行对比。

```bash
TRACKIO_DIR="$SHARED_ROOT/trackio" trackio show --project "$TRACKIO_PROJECT"
```

<a id="s-2-4-understand-the-configuration"></a>

#### 理解配置

张量并行与 [流水线并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=pipeline_parallelism)都设为 1，因此每块 GPU 都持有一份稠密模型副本。数据并行把 batch 分散到 8 块 GPU 上，而两次运行都启用了分布式优化器与通信重叠。

```bash
--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1
--expert-model-parallel-size 1 --context-parallel-size 1
--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather
--micro-batch-size 8 --global-batch-size 512
```

每块 GPU 上，一个 micro-batch 包含 8 条序列。跨 8 块 GPU，每个 micro-batch 处理 64 条序列；8 步[梯度累积](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=gradient_accumulation)产生大小为 512 的[全局 batch](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=revisiting_global_batch_size)。在序列长度为 4,096 时，每个优化器步消耗 2,097,152 个 token。保持这些量不变，稠密与 MoE 的单步耗时才可直接比较。

学习率遵循预热、稳定、衰减的调度，由 `--lr-decay-style WSD` 选定。它预热到 `5e-4`，随后保持该学习率，并在配置的 token 预算接近末尾时衰减。这次 120 次迭代的运行结束于稳定阶段；其停止条件不会缩短学习率调度。

完整的[激活重计算](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=activation_recomputation)使初始配置落在基线所用的显存预算之内。在 micro-batch 大小为 8、并使用原生交叉熵实现的情况下，对应的、不做重计算的运行在计算损失时耗尽了显存。我们在两个模型中都保留重计算，这样第一次对比就不会把模型改动与节省显存的改动混在一起。

```bash
--recompute-granularity full --recompute-method uniform --recompute-num-layers 1
--cross-entropy-loss-fusion --cross-entropy-fusion-impl native
```

把稠密运行的损失、梯度范数和单步耗时保留在 Trackio 中，作为参照。当你用专家替换前馈层时，这些度量能帮你看出该改动如何影响训练。

<a id="s-2-5"></a>

### 2.5 你的第一个 MoE

稠密模型对每个 token 应用同一个前馈网络。在 MoE 中，路由器为每个 token 从 64 个更小的专家中选出 8 个，使模型能容纳比任一 token 实际用到的更多的参数。我们选择专家宽度，使被选中的 8 个专家所含的前馈参数数量，与它们所替换的稠密层相同。

这样我们得到一个 68.6 亿参数的模型，每 token 约 12.2 亿激活参数。这份额外的容量伴随着一项新的代价：token 必须抵达其所选中的专家，而专家的输出必须返回到需要它们的进程。

![What an MoE layer changes](pics/figure-05.webp)

图 2.5.1 · [本地交互图](pics/interactive.html#hero-dense-to-moe) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-dense-to-moe)

<a id="s-2-5-replace-the-feed-forward-layers"></a>

#### 替换前馈层

传入 `moe` 时，启动器会选择 MoE 配置。使用与稠密运行相同的导出路径与 GPU 分区提交，并保持镜像、代码检出、分词器与数据清单不变：

```bash
sbatch --partition="$GPU_PARTITION" scripts/first_run.sbatch moe
```

[专家并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=expert_parallelism)从 1 增至 8，把这 64 个专家分布到节点的 8 块 GPU 上。每块 GPU 持有 8 个专家，而路由器为每个 token 从完整专家集合中选择 8 个。

```bash
--expert-model-parallel-size 8 --expert-tensor-parallel-size 1
--num-experts 64 --moe-ffn-hidden-size 1024 --moe-router-topk 8
--moe-token-dispatcher-type alltoall --moe-grouped-gemm
--moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3
--moe-router-dtype fp32 --moe-per-layer-logging
```

`alltoall` 在 GPU 之间搬运被路由的 token，分组 GEMM 执行本地专家的矩阵乘法。辅助损失以 `1e-3` 的系数促使路由器把工作分散到各专家。我们还在 fp32 下计算路由 logits 并启用逐层日志，从而得到第 3 章将要考察的初始设置与测量结果。

其余设置都保留在公共配置中，包括完整激活重计算。具体而言，稠密模型的 `--ffn-hidden-size 8192` 设置仍保留在脚本中，而 `--moe-ffn-hidden-size 1024` 则提供每个专家的宽度。

<a id="s-2-5-count-active-and-total-parameters"></a>

#### 统计激活参数与总参数

一个无偏置的 SwiGLU 专家有三个权重矩阵。隐藏维度为 2,048、专家宽度为 1,024 时，它们的合计大小为 `3 × 2048 × 1024 = 6,291,456` 个参数。因此，选择八个专家时每个 token 使用 50,331,648 个前馈参数，与稠密层的 `3 × 2048 × 8192` 个参数相当。

![图 2.5.2：稠密前馈层与 64 个专家按同一比例绘制。把一个 token 的 8 个专家首尾相接，其宽度恰好等于稠密层：激活参数相同，而存储的参数是前者的八倍](pics/figure-06.webp)

<b>图 2.5.2</b>：稠密前馈层与 64 个专家按同一比例绘制。把一个 token 的 8 个专家首尾相接，其宽度恰好等于稠密层：激活参数相同，而存储的参数是前者的八倍

全部 64 个专家合起来，前馈参数是原来的八倍。整个模型的增长倍数则更小，因为注意力、嵌入以及其他非专家参数的大小不变，而每层只增加一个小型路由器矩阵。将 16 层中的这些部分加总，总参数为 6.86B，激活参数为 1.221B，而稠密模型为 1.219B。

结果是总参数约为原来的 5.6 倍，而激活参数量几乎相同。激活参数量相同并不保证单步耗时相同：在专家之间分发 token 会改变 GPU 工作的组织方式，并引入通信。

<a id="s-2-5-keep-a-dense-reference"></a>

#### 保留一份稠密参照

只有一个专家且采用 top-1 路由的 MoE，计算的是与其来源稠密模型相同的函数，因此其训练表现也应与之相似。在我们的运行中，一个由稠密检查点 upcycling 而来、与稠密运行同时继续训练的 1 专家 MoE，在 15 个对齐的迭代步内与后者的差距始终不超过 0.00087。若改为让 MoE 从自己的初始化开始，这种比较就说明不了什么，因为两次运行在第 4 次迭代时已相差 2.72。MoE 一侧还记录到负载均衡损失恰好为 1，梯度中约有 32,770 个零值，而稠密运行最多只有 17 个：这些零来自路由器权重，只有一个专家时它们得不到梯度。这次对等性运行对稠密检查点做 upcycling，[3.6](#s-3-6) 节会回到这条路径。

![Training loss](pics/figure-07.webp)

图 2.5.3 · [本地交互图](pics/interactive.html#sanity-checks) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=sanity-checks)

在该固定版本上，只有对 `training.py` 做两处本地修改，这条 upcycling 路径才能在我们这里跑通。第一处修改通过关键字参数 `model` 将稠密模型传给检查点加载器（[`training.py#L3074-L3078`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L3074-L3078)），而 [`load_checkpoint`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/checkpointing.py#L2632-L2634) 将该参数命名为 `ddp_model`。第二处涉及为这次加载而构建的稠密模型：upcycling 代码在 `args` 中打开稠密形状开关（[`training.py#L3056-L3062`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L3056-L3062)），但模型构建器读取的是启动时保存的模型配置（[`training.py#L2917-L2926`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L2917-L2926)），因此该模型仍保持 MoE 层布局，加载会因缺少 `pre_mlp_layernorm` 键而中止。

确定性模式使一次运行可复现，从而让两次运行之间的差距具有意义。在该固定版本上，`--deterministic-mode` 要求交叉熵损失融合、TP 通信重叠和融合辅助损失内核均处于关闭状态（[`determinism.py#L28-L37`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/determinism.py#L28-L37)、[`determinism.py#L195-L210`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/determinism.py#L195-L210)），并且只接受 `NVTE_ALLOW_NONDETERMINISTIC_ALGO` 取值为 `0`（[`determinism.py#L85-L90`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/determinism.py#L85-L90)）；对于未设置的环境变量，它会自行设置 `NCCL_ALGO=Ring`、`NCCL_EP_HT_EM_AG_SCAN_MODE=1`、`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8`（[`determinism.py#L40-L50`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/determinism.py#L40-L50)）。[2.4](#s-2-4) 节的启动器会传入 `--cross-entropy-loss-fusion` 并导出 `NVTE_ALLOW_NONDETERMINISTIC_ALGO=1`，因此在添加该标志前要先去掉这两项。在这些设置下，把该 MoE 的 micro-batch 缩至 2、global batch 缩至 64，并跑 12 次迭代后，两次运行在每次迭代打印出的 lm loss、负载均衡损失、梯度范数和梯度零值数量都相同；没有这些设置时，lm loss 从第一次迭代起就不同，最大差值达 0.00063。

> **Recommendation**
>
> 在比较两次运行或排查 NaN 之前，先开启确定性模式。

开发 MoE 时，保留稠密运行及其配置作为参照。每当某项改动让训练变慢或损失不再改善，就回到 [Trackio](https://huggingface.co/docs/trackio) 中的稠密运行，在相同的 batch size 与序列长度下比较单步耗时、损失和梯度范数。两次运行中都出现的问题会把你引向它们共用的设置；只在 MoE 中出现的问题，则让你有理由去调查路由与专家执行。

![Measured router statistics](pics/figure-08.webp)

<b>图 2.5.4</b>：Trackio 中的合成稠密运行与 MoE 运行。这些曲线用于说明界面，并不代表实测的训练性能。

稠密参照能帮你决定从何处开始调查。第 3 章会逐一拆开 MoE 层，介绍理解其行为所需的各项测量。

<a id="s-3"></a>

## 3. MoE 训练剖析

[2.5](#s-2-5) 中的 MoE 增加了稠密训练从未有过的部分：一个为每个 token 挑选八个专家的路由器、各专家最终可能分到差异极大的工作量，以及一个在 GPU 之间搬运 token 的全对全通信。其中每一项都可能拖慢训练或损害损失，而与稠密参照之间的差距本身，并不能告诉你究竟是哪一部分造成的。

下图画的是一个 MoE 层，规模比我们的更小：16 个专家、top-4，而非 64 个专家、top-8，另外还多一个我们没有的共享专家。图中展示了一个批次的 token、路由器、专家，以及把各专家输出相加的求和。随后每一节都以同一张图的一个独立视图开篇，放大到该节覆盖的部分，因此你可以直接跳到需要的部分。少数视图还带有对应小节的一个结果，例如 Step [3.5](#s-3-5) Flash 的训练损失未能暴露出来的异常专家（rogue experts）（[3.6](#s-3-6)）<sup>[15](#note-step35-f4)</sup>。

![Chapter 3 at a glance](pics/figure-09.webp)

图 3 · [本地交互图](pics/interactive.html#hero-anatomy-zoom) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom)

在 [3.0](#s-3-0) 的监控设置之后，我们从路由器内部开始：它的分数如何变成被选中专家的权重，以及究竟是 token 选择专家，还是专家选择 token。接着是专家之间的负载不均、用多少专家与每个专家多大、哪些层才配专家，以及如何启动一次训练并保持稳定。最后我们看一个训练步在 GPU 上把时间花在了哪里。

<a id="s-3-0"></a>

### 3.0 监控：只需开启一次

在改动任何设置之前，先把那些能告诉你改动是否生效的监控打开。你暂时不必知道每个数字的含义：每一节都会在首次需要某个指标时介绍它（[3.1](#s-3-1) 中的 z-loss、[3.2](#s-3-2) 中的 MaxVio、[3.7](#s-3-7) 中的耗时与显存）。附录 [A.1](#s-a-1) 给出了每项测量的采集命令、计算方式与局限。

<a id="s-3-0-what-to-turn-on"></a>

#### 要开启什么

[2.5](#s-2-5) 的运行已经按层记录路由器损失（`--moe-per-layer-logging`），因此你能看出是哪一层出了问题（[3.1](#s-3-1)、[3.3](#s-3-3)、[A.1](#s-a-1)）。沿用 [Trackio](https://huggingface.co/docs/trackio) 启动器（来自 [2.4](#s-2-4)），并在 [2.5](#s-2-5) 的 flag 基础上加上这些 flag：

```bash
--save <dir> --save-interval <m>
--save-tokens-per-expert-interval <n>
--log-throughput --log-params-norm
--log-num-zeros-in-grad --log-max-attention-logit
```

Megatron 会把下面的 token 计数和激活 dump 写在 `--save` 之下（[`training.py#L3398-L3401`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L3398-L3401)），并在它旁边要求同时给出 `--save-interval`（[`arguments.py#L1321-L1323`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L1321-L1323)），因此这次运行也会把检查点存到那里。下一个 flag 记录每个专家收到了多少 token（[3.3](#s-3-3)、[A.1](#s-a-1)）。其余四个 flag 追踪运行的健康状况：吞吐量、参数范数、梯度中的零值以及最大的注意力 logit（[3.6](#s-3-6)、[A.1](#s-a-1)）。标量指标出现在与你的基线相同的 Trackio 项目中，而路由采集则留在各自的文件里。NaN 检查已经默认开启（[`arguments.py#L2825-L2827`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L2825-L2827)）。

<a id="s-3-0-what-to-capture-when-you-need-it"></a>

#### 需要时再采集什么

另外两项测量是范围受限的采集：只在某个问题需要时运行它们。

路由追踪记录每个 token 选中了哪些专家（[3.1](#s-3-1)、[3.3](#s-3-3)、[A.1](#s-a-1)）。它挂在路由器上的 hook 在 CUDA graph 重放时不会触发（[`router_trace.py#L23`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py#L23)），而且默认会追踪每一个迭代（[`training_config.py#L363-L367`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/config/training_config.py#L363-L367)），因此要关掉 graph 并给它设定范围：

```bash
--moe-routing-trace-path <dir> --moe-routing-trace-max-training-iters <n>
--cuda-graph-impl none
```

激活 dump 会把专家的激活保存在同一个 `--save` 目录下，因此你可以离线计算每个专家的激活范数（[3.4](#s-3-4)、[A.1](#s-a-1)）：

```bash
--save-activations-interval <n>
```

监控打开之后，我们从每个 token 的起点开始：路由器。它挑选专家，但每个专家在 token 的输出中究竟占多大分量？

<a id="s-3-1"></a>

### 3.1 路由器打分：logits 如何变成权重

![The router scores every routed expert for the blue token and keeps the top 4.](pics/figure-10.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=2&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=2&mini=1)

路由器把每个 token 变成每个专家一个 logit，在朴素的 top-k 路由中，最大的 top-k 个 logit 决定该 token 去往哪些专家。在这些 logit 与混合各专家输出的权重之间，还隔着四项选择。门控函数、输出缩放（乘到被选中专家输出加权和上的一个常数）与陡峭程度（路由器分数的尖锐程度，也就是 top 专家主导到何种地步）会改变每个被选中的专家在 token 输出中占多大分量，以及该输出有多大。在朴素的 top-k 路由中，对给定 token 的 logits 而言，它们都不会改变哪些专家胜出：每一项要么保持专家顺序不变，要么在 top-k 之后才起作用。

精度是例外。一个 [bf16](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=fp16_and_bf16_training) 路由器可能把两个接近的 logit 舍入为同一个值，从而改变胜出者，因此 fp32 路由器是这里唯一应当始终采用的设置。

下表列出了十个当前开放 MoE 在这四项上各自的选择，每个模型一行。

当前开放 MoE 如何配置自己的路由器，本节每个部分对应一列。数值取自各模型的 `config.json` 与建模代码，训练精度取自其技术报告；√k 为计算得出，仅在权重之和为 1 时给出。

| 模型 | 门控函数 | 输出尺度 | 锐度 | 路由器精度：训练中；推理代码中 |
| --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash | sqrt(softplus) | 重归一化，k = 6 时为 1.5（√k = 2.45） | 用一个温度设置，保持为 1.0<sup>[16](#note-hub-dsv41)</sup> | 未说明；fp32<sup>[16](#note-hub-dsv41)</sup> |
| Gemma 4 26B-A4B | softmax | 重归一化，再乘以逐专家学习到的缩放，k = 128 中取 8（√k = 2.83）<sup>[17](#note-tf-gemma4)</sup> | 路由器输入已归一化：RMSNorm、一个学习到的缩放与 1/√d<sup>[17](#note-tf-gemma4)</sup> | 未说明；bf16，softmax 用 fp32<sup>[17](#note-tf-gemma4)</sup> |
| GLM-5.3 | sigmoid | 重归一化，k = 8 时为 [2.5](#s-2-5)（√k = 2.83） | 无 | 未说明；fp32<sup>[18](#note-tf-glm-moe-dsa)</sup> |
| Inkling | sigmoid，在 top-6 与其 2 个共享专家上联合归一化<sup>[19](#note-tf-inkling)</sup> | 学习到的全局缩放的 8.0 倍，覆盖 6 个路由专家加 2 个共享专家（√8 = 2.83）<sup>[19](#note-tf-inkling)</sup> | 无 | 未说明；bf16<sup>[19](#note-tf-inkling)</sup> |
| Kimi K3 | sigmoid | 重归一化，k = 896 中取 16 时为 1.0（√k = 4）<sup>[20](#note-hub-kimi-k3)</sup> | 无 | 训练后 QAT 中高于 MXFP4<sup>[21](#note-k3-qat)</sup>；fp32<sup>[20](#note-hub-kimi-k3)</sup> |
| MiMo-V2.6-Pro-RL | sigmoid | 重归一化，无缩放因子，k = 8（√k = 2.83） | 无 | 未说明；fp32<sup>[22](#note-hub-mimo26)</sup> |
| North-Mini-Code | sigmoid | 不做重归一化：权重就是原始分数，k = 128 中取 8<sup>[23](#note-tf-cohere2-moe)</sup> | 无 | 未说明；bf16<sup>[23](#note-tf-cohere2-moe)</sup> |
| Qwen3.8-Flash-Next | softmax<sup>[24](#note-tf-qwen4-exp)</sup> | 重归一化，无缩放因子，k = 10（√k = 3.16）<sup>[24](#note-tf-qwen4-exp)</sup> | 无 | 未说明；bf16，softmax 用 fp32<sup>[24](#note-tf-qwen4-exp)</sup> |
| Step-5-Preview | sigmoid<sup>[25](#note-hub-step5-router)</sup> | 重归一化，k = 352 中取 8 时为 [3.0](#s-3-0)（√k = 2.83）<sup>[25](#note-hub-step5-router)</sup> | 无 | 未说明；fp32<sup>[25](#note-hub-step5-router)</sup> |
| ZAYA1-8B | 对 MLP 路由器的 logits 做 softmax<sup>[26](#note-tf-zaya)</sup> | 不做重归一化，16 个中取 top-1 外加一个 skip 专家<sup>[26](#note-tf-zaya)</sup> | 无 | RL 期间 softmax 用 fp32；bf16<sup>[26](#note-tf-zaya)</sup> |

先从门控函数开始。如果它从不改变胜出者，那它改变的是什么？

<a id="s-3-1-gating-function"></a>

#### 门控函数

softmax、sigmoid 与 sqrt(softplus) 对专家的排序方式相同，区别在于每个被选中的专家得到多大的权重。下图把一个 token 的 logits 从路由器不确定的状态抬到确信的状态：softmax 使 top 专家的占比越来越大，而 sigmoid 在大 logits 处饱和，于是确信的专家最终权重相等。当选择只依据门控分数时，各门控函数保持相同的排序。[3.3](#s-3-3) 的专家偏置在选择之前加到门控分数上（[`moe_utils.py#L936-L938`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L936-L938)），因此它把一个专家推动多远取决于分数的大小，换一个门控函数就可能改变 top-k。分组受限路由（[3.7](#s-3-7)）也可能如此，因为它按各组最佳分数之和来挑选组（[`moe_utils.py#L712-L715`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L712-L715)）。

![Gating function: how much routing weight does each top-k expert get?](pics/figure-11.webp)

图 3.1.1 · [本地交互图](pics/interactive.html#router-score-shape) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-score-shape)

图中 sqrt(softplus) 落在 softmax 与 sigmoid 之间：对正的 logits，随着尺度增大，两个权重之比趋于它们 logits 之比的平方根。DeepSeek-V4 从 sigmoid 切换到了 sqrt(softplus)<sup>[27](#note-dsv4-sqrtsp)</sup>。在 [Megatron](https://github.com/NVIDIA/Megatron-LM) 中，[3.3](#s-3-3) 的专家偏置需要 sigmoid 或 sqrt(softplus)：它在启动时会拒绝 softmax 搭配该偏置（[`transformer_config.py#L3139-L3147`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3139-L3147)），其 softmax 路径也从不加该偏置。提出该偏置的 Wang 等人<sup>[28](#note-lossfree-softmax)</sup> 解释了它为何不适配 softmax：softmax 的归一化使两个专家之间的差距取决于其他每个专家的分数，因此偏置更难调。他们仍然用它均衡了一个 softmax 路由器<sup>[28](#note-lossfree-softmax)</sup>。辅助损失对三者都有效（[`moe_utils.py#L998-L1014`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L998-L1014)）。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L913-L927"><code>moe_utils.py#L913-L927</code></a> (softmax, before or after top-k)</summary>

```text
913  if score_function == "softmax":
914      if use_pre_softmax:
915          scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
916          if precomputed_indices is not None:
917              top_indices = precomputed_indices
918              probs = torch.gather(scores, dim=1, index=top_indices)
919          else:
920              probs, top_indices = compute_topk(scores, topk, num_groups, group_topk)
921      else:
922          if precomputed_indices is not None:
923              top_indices = precomputed_indices
924              scores = torch.gather(logits, dim=1, index=top_indices)
925          else:
926              scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
927          probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L928-L941"><code>moe_utils.py#L928-L941</code></a></summary>

```text
928  elif score_function in ("sigmoid", "sqrtsoftplus"):
929      if score_function == "sigmoid":
930          scores = torch.sigmoid(logits.float())
931      else:
932          scores = torch.nn.functional.softplus(logits.float()).sqrt()
933      if precomputed_indices is not None:
934          top_indices = precomputed_indices
935          scores = torch.gather(scores, dim=1, index=top_indices)
936      elif expert_bias is not None:
937          scores_for_routing = scores + expert_bias.float()
938          _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
939          scores = torch.gather(scores, dim=1, index=top_indices)
940      else:
941          scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
```

</details>

(sigmoid, sqrt(softplus), bias only selects),

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3139-L3147"><code>transformer_config.py#L3139-L3147</code></a> (the bias refused with softmax)</summary>

```text
3139  if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
3140      "sigmoid",
3141      "sqrtsoftplus",
3142  ):
3143      raise ValueError(
3144          "Expert bias for aux-loss-free routing only supports 'sigmoid' and 'sqrtsoftplus' "
3145          "score functions. Please set --moe-router-score-function to 'sigmoid' or "
3146          "'sqrtsoftplus', or unset --moe-router-enable-expert-bias."
3147      )
```

</details>

</details>

> **Watch**
>
> 一旦所有被选中专家的 logits 都很大且为正，sigmoid 就给它们相等的权重，而模拟中放大后的 token 正停在这里：一个确信的路由器，配上 Sharpness 所回到的平坦门控。要判断某次训练的路由器是否会走到这一步，可打开 logits 记录路由追踪（[A.1](#s-a-1)），并逐层跟踪两个数值：top 专家的权重，以及路由熵——当一个专家占据大部分权重时熵低，权重分散时熵高。

> **Recommendation**
>
> 用专家偏置做均衡时（[3.3](#s-3-3)），使用 sigmoid（或 sqrt(softplus)），因为 Megatron 拒绝 softmax 搭配该偏置。否则使用 softmax，即 Megatron 的默认选项。

路由器的权重承担两项职责。它们用于挑选专家，同时也是混合各专家输出的数值：该层返回每个被选中专家的输出乘以其权重之后的求和。门控函数决定每个被选中的专家相对于其他专家的分量。它不决定这些专家合起来的分量：使用 softmax 时，top-k 权重之和小于 1，且每个 token 的求和不相同，因此该层输出的幅度随之浮动。那么，这个合并后的输出应该多大？

<a id="s-3-1-output-scale"></a>

#### 输出尺度

两个设置决定各专家合并后的输出有多大。第一个是重归一化：把选中的 k 个权重重新缩放，使其之和为 1，输出的幅度便不再随其和浮动。在 Krajewski 等人的工作中，粒度 8 下重归一化把验证损失从 2.219 降到 2.183<sup>[旁注2](#aside-2)</sup><sup>[29](#note-krajewski25-t6)</sup>。Megatron 默认做重归一化（[`moe_utils.py#L913-L942`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L913-L942)），`--moe-router-pre-softmax` 则关闭重归一化。top-1 下的 softmax 必须开启该 flag：只选一个专家时，对单个 logit 做 softmax 恒为 1，路由器得不到梯度（[`transformer_config.py#L3213-L3221`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3213-L3221)）。

<a id="aside-2"></a>

> **旁注 2**　粒度 8：专家小 8 倍、数量多 8 倍，每个 token 选中的专家也多 8 倍，因此参数与计算量保持不变；[3.4](#s-3-4) 比较了不同粒度。

![How to normalize routing weights before combining the experts’ outputs](pics/figure-12.webp)

图 3.1.2 · [本地交互图](pics/interactive.html#router-gate-gain) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-gate-gain)

模拟将玩具 token 从路由器不确定的状态扫描到确信的状态，专家之间不相关且 RMS 相等：不做重归一化时，路由输出的幅度跟随 top-k 的概率质量；做重归一化后，它保持在单个专家 RMS 的 1/√k 与单个专家的 RMS 之间。

第二个设置是路由缩放因子，即乘到结果上的常数。之所以需要它，是因为即便做了重归一化，路由输出的幅度仍取决于每个专家占多大权重。若全部权重都给一个专家，输出便具有该专家的均方根（RMS）；若 k 个互不相关、RMS 相等的专家获得相同权重，幅度会降到前者的 1/√k，接近 √k 的路由缩放因子可将其恢复。DeepSeek-V3 在 k = 8 时取 [2.5](#s-2-5)<sup>[30](#note-cfg-dsv3)</sup>，Kimi K2 取 2.827 ≈ √8。已发布的模型在该值上并不一致：上表中只有 GLM-5.3 与 Step-5-Preview 接近 √k，Kimi 则从 K2 的 √8 变为 K3 中 k = 16 时的 1.0<sup>[20](#note-hub-kimi-k3)</sup>。缩放路由输出同时也会改变它相对于共享专家输出的权重（[3.4](#s-3-4)）。

图中最后一行缩放的是专家的输入而非输出：Llama 4 把每个 token 送给一个专家，并在专家执行前将该 token 乘以该专家的 sigmoid 分数<sup>[31](#note-tf-llama4)</sup>。其 SwiGLU 专家没有偏置，因此输出大致按分数的平方缩小，该分数还会软化 SiLU 门。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L942-L947"><code>moe_utils.py#L942-L947</code></a> (renormalize, then scale)</summary>

```text
942      probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
943  else:
944      raise ValueError(f"Invalid score_function: {score_function}")
945
946  if scaling_factor:
947      probs = probs * scaling_factor
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3213-L3221"><code>transformer_config.py#L3213-L3221</code></a> (top-1 needs pre-softmax: softmax over one logit gives a zero gradient)</summary>

```text
3213  if (
3214      self.moe_router_topk == 1
3215      and self.moe_router_score_function == "softmax"
3216      and not self.moe_router_pre_softmax
3217      and self.moe_router_load_balancing_type != "sinkhorn"
3218  ):
3219      # Requires applying softmax before selecting the top-k when k is 1,
3220      # since softmax on a [num_tokens, 1] would yield a zero gradient.
3221      raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")
```

</details>

</details>

> **Watch**
>
> 不做重归一化时，路由输出的幅度逐 token 地跟随 top-k 概率质量，正是上文中带来更高损失的设置，因此要观察的数值是每个 token 的路由输出有多大，即其权重平方和的平方根。可从路由追踪中离线计算（[A.1](#s-a-1)）。

> **Recommendation**
>
> 在 top-k > 1 时保持重归一化开启；top-1 用 softmax 时使用 `--moe-router-pre-softmax`，否则路由器得不到梯度。路由缩放因子没有定论：只有当互不相关的专家获得相同权重时，√k 才能恢复路由输出的 RMS，而已发布模型在该值上并不一致。

权重与输出幅度都取决于 logits 有多尖锐。路由器可能过锐，由一个专家拿走全部权重；也可能过平，对 top-k 取平均。是什么决定了它的尖锐程度？

<a id="s-3-1-sharpness"></a>

#### 锐度

使用 softmax 时，线性路由器会随 token 的范数或路由器权重的增大而变得更尖锐：logits 相互拉开，top 专家拿走更多权重。下图将三种控制该倾向的方式与线性路由器作对比。logit 软截断主要压缩接近其上限的 logits。归一化路由器输入则去掉了来自 token 范数的那部分。门控 logit 归一化在专家之间对 logits 做标准化<sup>[32](#note-skywork-eq6)</sup>，从而把它们的离散程度设定到选定的尺度。

![What sets router sharpness as the token’s norm and router matrix grow?](pics/figure-13.webp)

图 3.1.3 · [本地交互图](pics/interactive.html#router-temperature) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-temperature)

图中普通的线性路由器会随 token 的范数或路由器矩阵的增大而变尖锐；软截断（Grok 2 在 30 处使用且不做重归一化<sup>[33](#note-grok2-softcap)</sup>）只有在大范数 token 的 logits 接近上限之后，才把其 top 权重拉回来。归一化输入（如 Gemma 4 所做<sup>[17](#note-tf-gemma4)</sup>）会让两个 token 的路由结果相近，但仍随矩阵增大而变尖锐；门控 logit 归一化则不受二者影响。Skywork-MoE 使用门控 logit 归一化，应对一个平到让该层对 top-k 专家取平均的门控<sup>[34](#note-skywork-f2)</sup>。使用后，训练损失有中等幅度的下降<sup>[35](#note-skywork-f3)</sup>。归一化路由器输入只在与专家嵌入一起时才做过消融<sup>[36](#note-xmoe-t3)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L1150-L1152"><code>router.py#L1150-L1152</code></a> (jitter, then plain linear gate)</summary>

```text
1150  # Apply input jitter
1151  input = self.apply_input_jitter(input)
1152  logits = self.gating(input)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L824-L831"><code>router.py#L824-L831</code></a> (multiplicative input jitter)</summary>

```text
824  if self.config.moe_input_jitter_eps is not None:
825      eps = self.config.moe_input_jitter_eps
826      if self.input_jitter is None:
827          self.input_jitter = torch.distributions.uniform.Uniform(
828              torch.tensor(1.0 - eps, dtype=input.dtype, device=input.device),
829              torch.tensor(1.0 + eps, dtype=input.dtype, device=input.device),
830          ).rsample
831      return input * self.input_jitter(input.shape)
```

</details>

</details>

> **Watch**
>
> 平坦门控，即对 top-k 专家取平均、使模型学得更差的门控，表现为 Max1/Max2（top 专家权重与次席权重之比）向 1 下滑，正如 Skywork-MoE 未做归一化时的情形<sup>[35](#note-skywork-f3)</sup>。可逐层跟踪该比值与 top 专家的权重，二者都取自路由追踪（[A.1](#s-a-1)）。

> **Recommendation**
>
> 若门控变平，Skywork-MoE 中门控 logit 归一化解决了该问题。在路由器输入上，Megatron 提供 Switch 式的乘性输入抖动，即 `--moe-input-jitter-eps`。

尖锐程度取决于 logits 之间的差距，而 softmax 会忽略所有 logits 共有的平移。bf16 不会：如果每个 logit 一起向上漂移，bf16 所能表示的数值之间的间隔会变大，接近的专家可能打平。这些平局会改变哪些专家胜出吗？

<a id="s-3-1-precision"></a>

#### 精度

对于并列的专家，top-k 的排序方式 PyTorch 并未规定<sup>[37](#note-torch-topk)</sup>。下图分别在有无 z-loss（对 logits 的 logsumexp 施加的惩罚）两种情况下，模拟在 64 个专家、top-8 的设置下用 bf16 路由器对相同 token 做路由。其模拟的 logits 按一个共享偏移向上漂移，并统计那些专家选择与 fp32 路由器不同的 token 数。

![Router precision: how often does bf16 rounding change the top-8?](pics/figure-14.webp)

图 3.1.4 · [本地交互图](pics/interactive.html#router-precision) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-precision)

随着模拟偏移上升，bf16 路由器的 logits 落在更粗的网格上，于是与 fp32 相比，会有更多 token 被分到不同的专家。z-loss 通过把 logits 压向负值来降低 logsumexp。在 64 选 8 的设定下，第 8 个 logit 位于 logsumexp 之下约 [3.5](#s-3-5)，因此在模拟中，带 z-loss 时它最终接近 −[2.2](#s-2-2)，不带 z-loss 时为 +[3.6](#s-3-6)；这两个量级上 bf16 取整的步长相同，改变专家的 token 数量也大致相当；只有 fp32 路由器没有翻转，因为 fp32 的取整精度比 bf16 细 65,536 倍<sup>[38](#note-stmoe-s34)</sup>。DeepSeek-V3.2、GLM-4.5 与 Kimi K2.5 在推理代码中用 fp32 计算路由器<sup>[39](#note-fp32-router-code)</sup>。支持 fp32 的理由建立在训练证据之上，而这些证据关乎稳定性。在 Switch Transformers 中，bf16 路由器发散，而 fp32 路由器以 bf16 的速度完成训练<sup>[40](#note-switch-t2)</sup>。在 ST-MoE 中，路由器 z-loss 让每次运行都保持稳定<sup>[41](#note-stmoe-t4)</sup>。各实验室很少说明训练路由器用的是哪种精度：在上表中，10 份报告里有 2 份提到这一点，10 份里有 5 份在推理代码中以 bf16 执行路由器的矩阵乘法。在路由器保持精度的同时，该层其余部分能比 bf16 再降多少，正是 [3.7 精度](#s-3-7-precision) 要回到的问题。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L124-L130"><code>router.py#L124-L130</code></a> (router dtype)</summary>

```text
124  # Convert to specified datatype for routing computation if enabled
125  router_dtype = input.dtype
126  if self.config.moe_router_dtype == 'fp32':
127      router_dtype = torch.float32
128  elif self.config.moe_router_dtype == 'fp64':
129      router_dtype = torch.float64
130  logits = router_gating_linear(input, self.weight, self.bias, router_dtype)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1424-L1435"><code>moe_utils.py#L1424-L1435</code></a> (bf16 operands, fp32 logits)</summary>

```text
1424  if te_general_gemm is not None and router_dtype != torch.float64:
1425      # cuBLASLt's non-FP8 bias epilogue expects bias and output to have the same
1426      # dtype. Router parameters may be BF16 while router logits are FP32, so cast the
1427      # small bias vector before passing it to TE.
1428      gemm_bias = bias.to(router_dtype) if bias is not None else None
1429      output = te_general_gemm(weight, inp, router_dtype, layout="TN", bias=gemm_bias)[0]
1430  elif bias is None:
1431      output = torch.mm(inp.to(router_dtype), weight.to(router_dtype).t())
1432  else:
1433      output = torch.addmm(
1434          bias.to(router_dtype), inp.to(router_dtype), weight.to(router_dtype).t()
1435      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L171-L184"><code>moe_utils.py#L171-L184</code></a> (z-loss)</summary>

```text
171  logsum = torch.logsumexp(logits, dim=-1)
172  z_loss_values = torch.square(logsum)
173
174  if padding_mask is not None:
175      # Invert padding_mask: True (padding) -> 0, False (valid) -> 1
176      valid_mask = ~padding_mask
177      # Only compute z_loss for valid (non-padding) tokens
178      z_loss_values = z_loss_values * valid_mask
179      # Compute mean over valid tokens only
180      num_valid_tokens = valid_mask.sum()
181      z_loss = z_loss_values.sum() / torch.clamp(num_valid_tokens, min=1.0) * z_loss_coeff
182  else:
183      z_loss = torch.mean(z_loss_values) * z_loss_coeff
184  return z_loss
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L761-L764"><code>router.py#L761-L764</code></a> (z-loss coefficient over TP×CP)</summary>

```text
761  if self.config.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled():
762      # Skip Z loss calculations when using torch.no_grad() or checkpointing.
763      moe_z_loss_coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
764      z_loss = z_loss_func(logits, moe_z_loss_coeff, padding_mask=padding_mask)
```

</details>

</details>

> **Watch**
>
> bf16 路由器可能让训练发散，Switch Transformers 中就是如此，因此有两个信号值得跟踪：z-loss，它跟踪 logits 向上漂移了多远；以及翻转率，即在 fp32 下重算路由器时专家发生改变的 token 所占比例。设置 `--moe-z-loss-coeff` 后，Megatron 会记录 z-loss，记录值已除以该系数（[`router.py#L805-L807`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L805-L807)），因此它的平方根就是 RMS logsumexp：我们的运行记录了 20.9，即 RMS logsumexp 约为 4.6。测量翻转率需要对相同输入与当前路由器状态做匹配的采集；[A.1](#s-a-1) 提供了一个有界的实时钩子，因为追踪中的初始权重快照跟踪不到后续训练中的更新。

> **Recommendation**
>
> 始终设置 `--moe-router-dtype fp32`。对于 logits 向上漂移的 softmax 路由器，加上 `--moe-z-loss-coeff 1e-3`，即 ST-MoE 的取值。DeepSeek-V3 的报告从未提到为其 sigmoid 路由器使用 z-loss<sup>[42](#note-dsv3-noz)</sup>。

<a id="section"></a>

#### 观察要点

| 环节 | 症状 | 要跟踪的信号 |
| --- | --- | --- |
| 门控函数 |  | 逐层记录 top 专家的权重与路由熵，取自开启 logits 记录的路由追踪（[A.1](#s-a-1)）。 |
| 输出尺度 | `learns badly`：不做重归一化时，路由输出的幅度随 top-k 的概率质量变化。重归一化降低了损失<sup>[29](#note-krajewski25-t6)</sup>。 | 每个 token 的路由输出有多大，即 √(Σ w²)，取自路由追踪（[A.1](#s-a-1)）。 |
| 锐度 | `learns badly`：门控平坦时，该层对其 top-k 个专家取平均<sup>[35](#note-skywork-f3)</sup>。 | 逐层记录 top 专家的权重，以及 Max1/Max2，即它的权重与第二名专家权重之比<sup>[35](#note-skywork-f3)</sup>，取自路由追踪（[A.1](#s-a-1)）。 |
| 精度 | `blows up`：bf16 路由器在 Switch Transformers 中发散<sup>[40](#note-switch-t2)</sup>。 | 记录的 z-loss 已除以其系数，因此它的平方根即 RMS logsumexp：20.9 约对应 4.6。用 [A.1](#s-a-1) 的匹配实时钩子，在相同输入与当前路由器状态下测量 fp32 路由翻转；追踪的初始权重快照无法精确重放后续训练的前向。 |

至此我们讨论的都是一个 token 的 logits 如何变成权重。门控函数决定每个被选中的专家占多少分量，重归一化与缩放因子决定它们合并后的输出有多大，锐度与精度决定分数有多尖锐、有多精确。所有这些都基于同一种设定：一个学习得到的路由器，由 token 挑选自己的 top-k。两者都可以改变：专家可以反过来挑选自己的 token，一张固定的表也可以取代学习得到的选择。究竟该由谁来做选择，token 还是专家？而选择本身是否必须通过学习得到？

<a id="s-3-2"></a>

### 3.2 路由策略：由谁选择，以及如何选择

![Each token picks its own experts, independently of the others.](pics/figure-15.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=3&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=3&mini=1)

token 选择式的 top-k 是默认做法：每个 token 给所有专家打分，并保留最好的 k 个。本节讨论改变这一点的两种方式。专家可以挑选自己的 token，而不是由 token 挑选专家；或者由一个固定的哈希完成挑选，完全不需要学习得到的路由器。

当前开放 MoE 如何挑选专家，以及哪些按 token id 查表，并以 Zhou 等人的研究模型作为专家选择的对照。当前模型的设置来自它们的 `config.json` 与建模代码；专家选择那一行来自论文<sup>[43](#note-zhou22-ec)</sup>。

| 模型 | 由谁选择 | 按 token id 查表 |
| --- | --- | --- |
| DeepSeek-V4-Pro | token 选择 | 前 3 个 MoE 层使用哈希路由<sup>[44](#note-hub-dsv4pro-route)</sup> |
| DeepSeek-V4.1-Flash | token 选择 | 第 1 层与第 14 层使用 Engram n-gram 记忆（2-gram 至 4-gram）；不使用哈希路由<sup>[45](#note-hub-v41-engram)</sup> |
| EC-CF2 8B/64E（Zhou 等）<sup>[43](#note-zhou22-ec)</sup> | 专家选择 | 无 |
| GLM-5.3 | token 选择 | 无 |
| Kimi K3 | token 选择 | 无 |
| Llama 4 Maverick | token 选择 | 无<sup>[46](#note-hub-llama4-route)</sup> |
| MiMo-V2.6-Pro-RL | token 选择 | 无 |
| Qwen3.8-Flash-Next | token 选择 | 第 1 层使用 n-gram 嵌入（2-gram 与 3-gram）<sup>[47](#note-hub-q38-ngram)</sup> |
| Step-5-Preview | token 选择 | 无<sup>[48](#note-hub-step5-route)</sup> |

在追问选择是否需要学习得到的路由器之前，必须先确定由谁来做选择，因为在 token 选择下，许多 token 可能都想选同一批专家，负载因此倾斜。是继续让每个 token 挑选自己的专家，还是改由每个专家挑选自己的 token？

<a id="s-3-2-who-selects"></a>

#### 由谁选择

在 token choice 下，许多 token 可能想要同一批专家，于是负载出现倾斜。expert choice 把两者的角色对调：每个专家取走自己最中意的 token，于是每个专家拿到相同的负载<sup>[43](#note-zhou22-ec)</sup>。代价是未来 token 泄漏<sup>[49](#note-lossfree-s52)</sup>：一个 token 能否得到某个专家，取决于它之后的 token。推理时那些 token 还不存在，因此路由与训练时不同<sup>[50](#note-et-ec-causal)</sup>。

expert threshold 是下图中的第三条规则，它无需查看未来 token 就能把负载保持在接近均匀的水平<sup>[50](#note-et-ec-causal)</sup>。作为交换，每个 token 得到的专家数量可变。在一个 575M 参数的模型中，无论是否做均衡，它都取得了比 token choice 更低的损失（2.844 对约 2.89）<sup>[51](#note-et-t1)</sup>。

![Who selects the experts: what does each rule do to load and causality?](pics/figure-16.webp)

图 3.2.1 · [本地交互图](pics/interactive.html#who-picks) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=who-picks)

图中，该序列偏向专家 1，而 token choice（图中按不加均衡器绘制）会让它过载。expert choice 均衡了负载，但后续 token 会挤掉先前的选择；而 expert threshold 的阈值来自同样偏向专家 1 的更早批次，因此它能在不修改任何选择的情况下把负载维持在目标附近，代价是每个 token 的专家数量可变。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L891-L897"><code>moe_utils.py#L891-L897</code></a> (per-token top-k, token choice only)</summary>

```text
891  # Sorting top-k turned off during inference
892  return torch.topk(
893      scores,
894      k=topk,
895      dim=1,
896      sorted=torch.is_grad_enabled() or is_batch_invariant_mode_enabled(),
897  )
```

</details>

</details>

> **Watch**
>
> token choice 留下的倾斜会让该步变慢。它体现在 token 计数上，即每层每个专家的 token 数，`--save-tokens-per-expert-interval` 会记录这些计数（[A.1](#s-a-1)），而解读它们的最佳方式是 MaxVio，即最忙专家的负载高出均值多少<sup>[旁注3](#aside-3)</sup><sup>[52](#note-lossfree-maxvio)</sup>。

<a id="aside-3"></a>

> **旁注 3**　MaxVio 是 maximal violation（最大违反度）的缩写：（最忙专家的负载减去平均负载）除以平均负载。0 表示完全均匀；1 表示最忙的专家拿到两倍于平均的量。提出 [3.3](#s-3-3) 中专家偏置的 Wang 等人定义了该指标。

> **Recommendation**
>
> 使用 token choice，即 [Megatron](https://github.com/NVIDIA/Megatron-LM) 所训练的路由，并用 `--moe-router-topk` 设置 k。

无论由 token 还是由专家来做挑选，到目前为止的选择始终来自一个学习到的路由器，因此路由本身必须被训练。路由真的需要学习吗，还是更简单的规则也能挑选专家？

<a id="s-3-2-hash-layers"></a>

#### 哈希层

在 DeepSeek-V4 的前 3 个 MoE 层中，一张固定表把每个 token id 映射到它的专家<sup>[53](#note-dsv4-s41)</sup>，路由器只保留下来提供权重<sup>[54](#note-dsv4-gate-code)</sup>。该表是 token id 的一个固定哈希<sup>[27](#note-dsv4-s21)</sup>，而在我们的探查中，它对高频 token 的分散效果并不比随机表更好。选择环节没有任何可学习的东西，哈希层在最大 4.5B 的模型中与 Switch 层和 BASE 层<sup>[旁注4](#aside-4)</sup>持平<sup>[55](#note-roller-s52)</sup>。下图把学习式路由与哈希路由并排放在一起，其上方是第三种按 token id 查找的方式：Engram，它把每个 token 的最后 2 到 4 个 token 哈希进若干嵌入表，并把读到的行加到隐藏状态上<sup>[56](#note-engram-s23)</sup>。DeepSeek-V4.1-Flash 在两层中保留了 Engram，但每一层的专家都由其学习到的路由器挑选<sup>[57](#note-dsv41-s242),[58](#note-dsv41-engram)</sup>。

<a id="aside-4"></a>

> **旁注 4**　Lewis 等人的专家均衡分配，它通过求解一个线性分配来路由，使每个专家分到相同数量的 token。

![Learned or hash routing: what selects each token’s experts?](pics/figure-17.webp)

图 3.2.2 · [本地交互图](pics/interactive.html#router-authority) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-authority)

图中的两个路由器对“the”一词的处理不同：学习到的路由器依据上下文逐一选择，而哈希层把每一个“the”都送给其表行所指的六个专家，即使途中有一个分数更高的专家也如此。两行都把各自的六个专家加权，使其和为 V4-Flash 的路由缩放因子 1.5<sup>[59](#note-cfg-v4flash-rs)</sup>，图中用平均 Jaccard 相似度衡量四个“the”的专家集合有多相似。哈希层放弃的是上下文：同一个 token id 总是选中相同的专家，无论其周围是什么。它的扩展性也比学习式路由更差。Clark 等人改变了模型中有多少层是 MoE 层。只有一个 MoE 层时，哈希路由在他们比较的路由方法中损失最低，但随着更多层变成 MoE 层，它不再改善，而他们学习到的路由器持续变好<sup>[60](#note-clark-appd)</sup>。而且没有任何偏置能重新均衡它<sup>[54](#note-dsv4-gate-code)</sup>：高频 token 会让分配给它们的专家过载，而没有什么能把它们移开。V4.1-Flash 去掉了哈希层，只保留 Engram，而 Engram 不挑选专家<sup>[45](#note-hub-v41-engram)</sup>。

在 Megatron 中，`--moe-num-hash-layers` 把前若干个 MoE 层设为哈希层（[`router.py#L304-L308`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L304-L308)）。它们从一张 token 到专家的表（`tid2eid`）中读取每个 token 的专家，该表每个词表条目一行；若不加载该表，Megatron 会用轮转的占位表填充它（[`router.py#L313-L329`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L313-L329)）。由于这些层中的专家偏置处于关闭状态，训练过程中没有任何东西会纠正一张坏表，因此这张表很重要。Roller 等人比较了构造它的几种方式：随机表，以及把最高频的 token 贪心地摊到最空的专家上的表，两者达到的困惑度大致相同，后者更均衡；而按嵌入聚类对相似 token 分组的方式明显更差<sup>[61](#note-roller-hashfn)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L304-L308"><code>router.py#L304-L308</code></a> (first N layers hashed)</summary>

```text
304  self.is_hash_layer = (
305      not self.is_mtp_layer
306      and hash_moe_layer_threshold > 0
307      and layer_number <= hash_moe_layer_threshold
308  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L322-L326"><code>router.py#L322-L326</code></a> (placeholder round-robin table)</summary>

```text
322  token_ids = torch.arange(self.config.hash_moe_vocab_size, device=self.weight.device)
323  expert_offsets = torch.arange(self.topk, device=token_ids.device)
324  self.tid2eid = ((token_ids[:, None] + expert_offsets) % self.num_experts).to(
325      torch.int32
326  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L898-L905"><code>router.py#L898-L905</code></a> (experts looked up by token id)</summary>

```text
898  flat_ids = input_ids.T.reshape(-1)
899  assert flat_ids.numel() == logits.shape[0], (
900      f"input_ids contains {flat_ids.numel()} tokens, but router logits contain "
901      f"{logits.shape[0]}."
902  )
903  # Token IDs address the real tokenizer vocabulary; reject out-of-range IDs,
904  # including negative IDs, without clamping them to another token's experts.
905  default_top_indices = self.tid2eid.index_select(0, flat_ids).long()
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L914-L916"><code>router.py#L914-L916</code></a> (weights still from the gate)</summary>

```text
914  def _compute_hash_topk(scores, topk, num_groups=None, group_topk=None):
915      del topk, num_groups, group_topk
916      return scores.gather(1, default_top_indices), default_top_indices
```

</details>

再加上几行代码，从 Hub 加载 V4-Flash 的 `layers.0.ffn.gate.tid2eid`，并按专家统计 token 数

</details>

> **Watch**
>
> 一张使某些专家过载的表会让该步变慢，而由于训练过程中没有任何东西重新均衡它，应在训练早期就做检查：用 `--save-tokens-per-expert-interval` 写出的 token 计数（[A.1](#s-a-1)），比较哈希层与学习层中每个专家的 token 数。

> **Recommendation**
>
> 仅用它来复现 DeepSeek-V4 的前几层。像 V4 那样加载一张固定的哈希表<sup>[27](#note-dsv4-s21)</sup>，或加载一张按频率均衡的表，而不要使用 Megatron 的轮转占位表。

<a id="section-2"></a>

#### 观察要点

| 环节 | 症状 | 观察信号 |
| --- | --- | --- |
| 由谁选择 | `slow`：采用 token 选择时，一些专家分到的 token 多于其他专家。`learns badly`：采用专家选择时，推理时的路由与训练时的路由不一致。 | 逐层 MaxVio<sup>[52](#note-lossfree-maxvio)</sup>，即最繁忙专家的负载高出均值多少，由 token 计数得出（[A.1](#s-a-1)）。 |
| 哈希层 | `slow`：高频 token 可能压垮其哈希所分配的专家，且没有任何偏置能改变这一点。 | 哈希层中每个专家分到的 token 数，与学习得到的层相比，由 token 计数得出（[A.1](#s-a-1)）。 |

专家选择与专家阈值能让负载保持均衡或接近均衡，而没有任何偏置能改变哈希表的负载。Megatron 训练的是学习得到的 token 选择，到目前为止，还没有什么能阻止大量 token 挤向同样的少数专家。专家拥挤是 MoE 的第一个真实失效模式，那么，在路由器持续学习的同时，我们如何让 token 均匀分散到各专家上？

<a id="s-3-3"></a>

### 3.3 负载均衡

![Each square is one token’s pick, stacked in the expert it went to.](pics/figure-18.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=4&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=4&mini=1)

当许多 token 选中同一批专家时，会出现两个问题。持有最繁忙专家的 GPU 工作量最大，其他 GPU 要等它，于是它决定了每步的时间；而如果路由器持续把 token 送往同样的少数专家，其余专家只分到少量 token，其参数大部分闲置。第一项代价更容易测量：在路由被强制均衡时，同一模型在初始化时快了 1.5 倍。

强制均衡路由只展示了应当追求的速度，因为它丢弃了路由器学到的东西。要在路由器持续学习的同时接近这一速度，有两类修正手段：辅助损失与无损失偏置，它们以不同方式均衡负载。辅助损失增加一个奖励均衡负载的项，于是路由器的梯度把其概率推向分散 token，代价是这股梯度与 LM 损失相互竞争。偏置只改变被选中的专家是哪些。无论选哪种，其均衡所覆盖的范围（一个序列、一个微批还是全局批）决定了“均衡”的含义。

各模型作者报告的均衡方案。辅助损失与选择偏置可以同时使用。“范围”指负载被均衡的 token 范围；MiMo 一行针对的是 RL 而非预训练。

| 模型 | 辅助损失 | 范围 | 选择偏置 | 分位数均衡 |
| --- | --- | --- | --- | --- |
| DeepSeek-V3<sup>[62](#note-dsv3-alpha)</sup> | 按序列计算的小损失，系数 0.0001 | 批级偏置，另加按序列的损失 | 固定步长的专家偏置 | 否，固定步长更新 |
| DeepSeek-V4.1-Flash<sup>[63](#note-balance-dsv41)</sup> | 按序列计算的小损失，系数 0.0001 | 文本与图像负载分别均衡，另加按序列的损失 | 按模态分别设置偏置，更新速度为 0.001 | 采用无辅助损失的偏置策略 |
| Kimi K3<sup>[64](#note-balance-k3)</sup> | 被描述为无辅助损失 | 全局批 | 偏置由分数间隔导出，在下一步应用 | 是，全局批直方图估计 |
| LongCat-Flash<sup>[65](#note-balance-longcat)</sup> | 设备级均衡损失 | 全局批 FFN 目标，另加序列内的设备级均衡 | PID 控制的专家偏置；恒等专家不参与偏置更新 | 否，PID 更新 |
| MiMo-V2.6-Pro-RL<sup>[66](#note-balance-mimo26)</sup> | RL 期间冻结路由器 | 保留 RL 前的路由器 | 报告评估的是冻结，而非新的偏置更新规则 | 未报告 RL 下的新均衡更新 |
| Qwen3 MoE<sup>[67](#note-balance-qwen3)</sup> | 全局批均衡损失 | 全局批 | 公开的路由器中无选择偏置<sup>[68](#note-hf-qwen3moe)</sup> | 否，采用辅助损失方法 |

在比较各均衡器之前，需要知道不均衡的负载会损失多少速度，因为下文每个均衡器都应以强制均衡路由的吞吐量为基准来评判。那 1.5 倍从何而来，又该如何在我们自己的环境中测量？

<a id="s-3-3-cost-of-imbalance"></a>

#### 不均衡的代价

为看清不均衡的代价，我们用三种方式对同一模型做路由。强制均衡路由，即 [Megatron](https://github.com/NVIDIA/Megatron-LM) 的 `--moe-router-force-load-balancing`，用随机 logits 替换路由器的 logits，使每个专家分到大致相同的负载，这构成了最佳情形，达到 149.4 TFLOP/s。

强制偏置路由，即 `--moe-router-force-biased`，给这些随机 logits 加上一个大小递增的共享随机偏置，于是一小部分专家分到越来越多的 token：这相当于调节负载不均衡程度的旋钮。把旋钮拧到尽头，吞吐量降到 100.5 TFLOP/s；对该路由的一次重放（其辅助损失与记录值一致）显示，最繁忙的专家收到了每个 token，MaxVio 为 7，这已是 64 个专家上 top-8 路由所能达到的最不均衡程度。情况还可能更糟：在重放中，最繁忙的那些专家分散在多个 GPU 上，因此最繁忙的 GPU 只承担约两倍于均值的负载；若它们全落在一个 GPU 上，该 GPU 将承担大部分专家计算。

实际训练会使用的路由器是学习得到的路由器，它起初远离那个最佳情形：一个新初始化的路由器在前 40 次迭代中的速度与最差的强制情形一样慢。下图比较了这三者。训练必须在不对路由器的选择施加强制的前提下缩小这一差距，本节余下部分按各均衡方法能把学习得到的路由器带到多接近强制均衡吞吐量来比较它们。

![How much throughput does uneven expert load cost?](pics/figure-19.webp)

图 3.3.1 · [本地交互图](pics/interactive.html#forced-balance-ab) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=forced-balance-ab)

图中，强制偏置越大，吞吐量越低，因为少数专家拿走了更多 token；而学习得到的路由器的起始水平与最不均衡的那次强制运行相当。最繁忙的专家决定了单步耗时，因为全对全通信会把路由到某个 GPU 本地专家的每个 token 都交给它——在我们的运行中是 64 个中的 8 个——而下一次全对全通信要等最慢的 GPU。一个 GPU 的负载是其本地专家负载之和，因此它可以比逐专家负载更均衡。这也解释了为什么均衡损失可以按 GPU 而非按专家计算：DeepSeekMoE 的设备级均衡损失把每个 GPU 的专家汇总成一项<sup>[69](#note-dsmoe-device)</sup>，下一张图把它与专家级损失作了对比。

![Expert-level or device-level balance loss: which moves the router less?](pics/figure-20.webp)

图 3.3.2 · [本地交互图](pics/interactive.html#device-level-balance-loss) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=device-level-balance-loss)

在同一个玩具批次上训练，每个 GPU 两个专家，其中一个是 LM 偏好的那四个之一：两种损失都能让各 GPU 均衡，而设备级损失把路由器拉离 LM 期望的程度更小，因为它只看每个 GPU 的总量，而上述专家放置使这个总量更接近均匀。问题在于每个 GPU 内部的专家仍然不均衡，因此单个专家仍可能拿走该 GPU 的大部分 token。DeepSeekMoE 对两种损失采用不等权重的理由与此相同：严格的专家级均衡会损害模型质量，因此它设置较大的设备级因子，同时保留一个较小的专家级因子来防止路由坍缩<sup>[69](#note-dsmoe-device)</sup>。DeepSeek-V2 以 0.05 对 0.003 运行这两项损失<sup>[70](#note-dsv2-coeffs)</sup>。DeepSeek-V3 的报告不再提及设备级损失：它用一个偏置和一个小幅的逐序列损失来均衡每个专家，两者都在本节后文讨论<sup>[42](#note-dsv3-nodevice)</sup>。

同样的不均衡在推理服务中也要耗费时间，因此生产中的前沿 MoE 会把它压得很小：DeepSeek 在服务 DeepSeek-V4.1-Flash 时，最慢的 GPU 最多为均值的 1.09 倍<sup>[71](#note-deepinfer-eplb)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L1185-L1193"><code>router.py#L1185-L1193</code></a> (force switches in forward)</summary>

```text
1185  if self.config.moe_router_force_load_balancing:
1186      # Apply force load balancing with random logits for benchmark
1187      logits = apply_random_logits(logits)
1188
1189  if self.config.moe_router_force_biased is not None:
1190      # Apply biased logits with shared random bias across all ranks
1191      logits = apply_biased_logits(
1192          logits, self.config.moe_router_force_biased, self.layer_number
1193      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1301-L1314"><code>moe_utils.py#L1301-L1314</code></a> (random logits per rank)</summary>

```text
1301  @staticmethod
1302  def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
1303      """
1304      Forward pass returns random logits with rank-specific seed.
1305
1306      Args:
1307          logits (torch.Tensor): The logits.
1308
1309      Returns:
1310          torch.Tensor: The random logits.
1311      """
1312      with get_cuda_rng_tracker().fork(get_expert_parallel_rng_tracker_name()):
1313          random_logits = logits.clone().normal_()
1314      return random_logits
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1353-L1370"><code>moe_utils.py#L1353-L1370</code></a> (shared per-layer bias)</summary>

```text
1353  @staticmethod
1354  def forward(ctx, logits, std, layer_number):
1355      """Forward pass: apply random bias to logits."""
1356      # Check cache if reuse mode (negative std)
1357      if std < 0 and layer_number in RandomSTEShared._cache:
1358          return logits + RandomSTEShared._cache[layer_number]
1359
1360      # Generate random bias with shared seed across all ranks
1361      with get_cuda_rng_tracker().fork(get_data_parallel_rng_tracker_name()):
1362          bias = torch.empty(logits.shape[-1], device=logits.device, dtype=logits.dtype).normal_(
1363              std=abs(std)
1364          )
1365
1366      # Cache if reuse mode
1367      if std < 0 and layer_number is not None:
1368          RandomSTEShared._cache[layer_number] = bias
1369
1370      return logits + bias
```

</details>

</details>

> **Watch**
>
> 不均衡表现为某一步变慢，因此要盯的数字是相对于强制均衡对照运行的 TFLOP/s。要看清损失的时间去了哪里，请看 [3.7](#s-3-7) 中做过性能分析的那一步：它运行在一个不均衡的路由器上，而 [3.7](#s-3-7) 说明了如何判断拖慢其全对全通信的是否正是不均衡。

> **Recommendation**
>
> 每套配置只用一次，作为对照运行：`--moe-router-force-load-balancing` 给出均衡时的吞吐量，供每种均衡器与之比较。绝不要用它来训练。

强制路由显示了均匀负载能跑多快，但它用随机 logits 替换了路由器的 logits，因此只能作为对照运行，绝不能作为训练手段。如何在训练过程中把学习到的路由器引向均匀负载？先从最古老的方案说起：一个损失项。

<a id="s-3-3-aux-loss"></a>

#### 辅助损失

最古老的方案是增加一个损失项，即辅助损失：系数乘以专家数，再乘以对专家的求和，其中每一项是该专家占微批次 token 的比例乘以其平均路由器概率（[`moe_utils.py#L148-L152`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L148-L152)）。它的梯度把路由器概率拉离 LM 期望的分布，朝着均匀负载移动。下面用四种设置路由同一个批次：不做均衡、小系数与大系数的辅助损失、以及无损失偏置。

![Aux loss or loss-free bias: what does each give up to balance the load?](pics/figure-21.webp)

图 3.3.3 · [本地交互图](pics/interactive.html#aux-load-balancing-loss) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=aux-load-balancing-loss)

图中的两种均衡器以不同方式分摊了负载：辅助损失把路由器的概率拉离 LM 损失期望的分布，系数越大偏离越远；而无损失偏置只改变哪些专家被选中，均衡效果最好，代价是它改变的选路决策最多。辅助损失的这种拉力使其系数成为一种权衡：系数过大会损害 LM 损失，系数过小则负载仍然不均衡。Yuan3.0 在 10B 模型上对 DeepSeek-V3 的逐序列辅助损失所做的消融（见下一张图）展示了这两面：测试损失随系数从 1e-3 增至 0.1 而上升；而最小的系数 1e-4 虽比完全不加辅助损失略好，却仍使某一层中最繁忙的专家拿到的 token 约为最少使用者的 13.6 倍<sup>[72](#note-yuan3-t1),[73](#note-yuan3-l144)</sup>。

![How does aux-loss strength trade expert balance for test loss?](pics/figure-22.webp)

图 3.3.4 · [本地交互图](pics/interactive.html#aux-coeff-sweep) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=aux-coeff-sweep)

图中最小的系数仍使负载不均衡，而能实现均衡的那个系数 1e-2 抬高了测试损失。Megatron 用 `--moe-aux-loss-coeff` 配合 `--moe-router-load-balancing-type aux_loss` 设置该系数，每种损失类型一个系数，并应用到每一层。Motif 3 发现其最早的几个 MoE 层更容易出现不均衡，于是给它们更强的辅助损失权重<sup>[74](#note-motif3-aux)</sup>。本章后文会再回到最前面几层。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L148-L152"><code>moe_utils.py#L148-L152</code></a> (Σ f·P times coefficient)</summary>

```text
148  aggregated_probs_per_expert = probs.sum(dim=0)
149  aux_loss = torch.sum(aggregated_probs_per_expert * tokens_per_expert) * (
150      num_experts * moe_aux_loss_coeff / (topk * total_num_tokens * total_num_tokens)
151  )
152  return aux_loss
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L515-L536"><code>router.py#L515-L536</code></a> (counts over one micro-batch)</summary>

```text
515  aux_loss_coeff = self.get_aux_loss_coeff("aux_loss")
516  if aux_loss_coeff == 0:
517      return probs
518
519  global_tokens_per_expert, local_num_tokens, total_num_tokens = (
520      get_tokens_per_expert_and_token_count(
521          routing_map=routing_map,
522          reduce_group=self.tp_cp_group,
523          topk=self.topk,
524          with_padding_mask=with_padding_mask,
525      )
526  )
527
528  aux_loss = switch_load_balancing_loss_func(
529      probs=scores_for_aux_loss,
530      tokens_per_expert=global_tokens_per_expert,
531      total_num_tokens=total_num_tokens,
532      topk=self.topk,
533      num_experts=self.config.num_moe_experts,
534      moe_aux_loss_coeff=aux_loss_coeff,
535      fused=self.config.moe_router_aux_loss_fusion,
536  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L459-L472"><code>router.py#L459-L472</code></a> (coefficient per loss type)</summary>

```text
459  def get_aux_loss_coeff(self, aux_loss_type: str) -> float:
460      """Return the aux loss coeff for the given auxiliary loss type.
461      If the auxiliary loss type is not found, return 0.0.
462      """
463      if isinstance(self.routing_type, str):
464          if self.routing_type == aux_loss_type:
465              return self.config.moe_aux_loss_coeff
466      if isinstance(self.routing_type, list):
467          try:
468              idx = self.routing_type.index(aux_loss_type)
469              return self.config.moe_aux_loss_coeff[idx]
470          except ValueError:
471              return 0.0
472      return 0.0
```

</details>

</details>

上方四列图下方那行实测数据来自 Wang 等人，他们提出了无损失偏置，并在一个含 64 个路由专家、top-6 的 1B MoE 上把它与逐序列辅助损失做了比较。在其基线系数 1e-3 下，验证集上的 MaxVio（最大违反度）为 0.72、困惑度为 9.56，而使用偏置时为 0.04 和 9.50<sup>[75](#note-lossfree-t2)</sup>；不加辅助损失时 MaxVio 升至约 5.1，系数为 1e-2 时降至约 0.1，同时困惑度升至约 9.69<sup>[76](#note-lossfree-f2)</sup>。

这个系数为 1e-3 的辅助损失就是“不均衡的代价”中的学习型路由器，到其 120 次迭代结束时，它已攀升至 125 TFLOP/s。

> **Watch**
>
> 系数设得太高会让模型学得更差，设得太低则负载仍不均衡，因此要把 LM loss 与均衡度放在一起观察。均衡度最好从 MaxVio 读出，而不是看辅助损失本身。该损失把每个专家分到的 token 份额乘以其平均路由器概率，因此当路由器概率被压平时，无论各 token 份额如何，读到的损失都与均匀负载时相同，一个完美均衡的读数可能掩盖着倾斜的负载。Sigma-MoE-Tiny 就遇到了这种情况：在其低层中，损失通过压平概率降到了最小值，而负载仍不均衡<sup>[77](#note-sigma-early)</sup>。`--moe-per-layer-logging` 会将该值按层记录为 `load_balancing_loss`，并除以系数。

> **Recommendation**
>
> 当最简单的均衡器就够用时选它：`aux_loss`，系数约 1e-3，如我们在 [2.5](#s-2-5) 中的首次 MoE 运行。负载仍不均衡就调高，LM loss 受损就调低<sup>[72](#note-yuan3-t1)</sup>。

我们迄今使用的辅助损失统计的是单个 micro-batch 内每个专家的负载，这留下一个尚未提出的问题：负载应当在哪些 token 上保持均衡？你可以按每条序列均衡，按每个 micro-batch 均衡，或按整个 global batch 均衡，下一部分会对比这三者。

<a id="s-3-3-scope"></a>

#### 作用范围

想一想一个 micro-batch 里装的是什么。预训练流水线常常让每个 micro-batch 取自单一领域，比如全是代码，于是一个要求在该 micro-batch 内部负载均衡的损失会把代码 token 铺到所有专家上，没有专家能专门处理代码<sup>[78](#note-qiu-l57)</sup>。改为在整个 global batch 上均衡，由于其中混合了多个领域，只要其他领域的 token 填满其余专家，代码 token 就可以聚集到少数专家上。Qiu 等人只在后一种设置下看到专家按领域专业化，它也降低了他们的困惑度<sup>[79](#note-qiu-t1)</sup>。代价由 GPU 承担：在每个 micro-batch 内部，负载不再均衡，他们 43B 模型的单步耗时慢了约 6%，其中约 1% 来自通信开销，其余主要来自不均衡的负载<sup>[80](#note-qiu-s42),[81](#note-qiu-t5)</sup>。

单条序列是其中最紧的范围。按每条序列分别均衡会把每条序列都铺到所有专家上，即使某个 micro-batch 混合了多个领域；DeepSeek-V2-Lite 就以这种方式统计它唯一的均衡损失，那是一个专家级损失<sup>[82](#note-dsv2-seq)</sup>；DeepSeek-V3 也保留了一个小的此类损失，以防单条序列堆积到少数专家上、而整个 batch 看起来仍然均衡<sup>[42](#note-dsv3-seqwhy)</sup>。下图并排展示这三种范围，每块 GPU 各持有来自两个领域的两条序列：范围越紧，专家越难集中到某个领域；范围越松，每块 GPU 承载的负载越不均衡。

![Load-balancing scope: experts per domain, or even load per GPU?](pics/figure-23.webp)

图 3.3.5 · [本地交互图](pics/interactive.html#global-batch-balance-loss) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=global-batch-balance-loss)

在该模拟中，按序列的损失把代码序列铺到所有专家上，micro-batch 损失让每块 GPU 上的两个领域在它们之间划分专家，而 global batch 损失让代码 token 大多落在它们偏好的两个专家上，代价是每块 GPU 上的负载最为不均衡。Megatron 通过负载均衡类型来选择范围：`aux_loss` 按 micro-batch 均衡，`seq_aux_loss` 按序列均衡，`global_aux_loss` 在整个 global batch 上均衡。要组合多种范围，就传入多个类型以及按同一顺序一一对应的系数，例如 `--moe-router-load-balancing-type aux_loss seq_aux_loss --moe-aux-loss-coeff 1e-3 1e-4`。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L567-L589"><code>router.py#L567-L589</code></a> (per-sequence counts, ÷ bsz)</summary>

```text
567  scores_for_aux_loss = scores_for_aux_loss.reshape(seq_length, -1)
568  routing_map = routing_map.reshape(seq_length, -1)
569
570  global_tokens_per_expert, local_num_tokens, total_num_tokens = (
571      get_tokens_per_expert_and_token_count(
572          routing_map=routing_map,
573          reduce_group=self.tp_cp_group,
574          with_padding_mask=with_padding_mask,
575          topk=self.topk * bsz,
576      )
577  )
578
579  aux_loss = (
580      switch_load_balancing_loss_func(
581          probs=scores_for_aux_loss,
582          tokens_per_expert=global_tokens_per_expert,
583          total_num_tokens=total_num_tokens,
584          topk=self.topk,
585          num_experts=self.config.num_moe_experts,
586          moe_aux_loss_coeff=seq_aux_loss_coeff,
587          fused=self.config.moe_router_aux_loss_fusion,
588      )
589      / bsz
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L617-L628"><code>router.py#L617-L628</code></a> (global counts, running average)</summary>

```text
617  global_tokens_per_expert, local_num_tokens, total_num_tokens = (
618      get_tokens_per_expert_and_token_count(
619          routing_map=routing_map,
620          reduce_group=self.tp_dp_cp_group,
621          with_padding_mask=with_padding_mask,
622          topk=self.topk,
623      )
624  )
625
626  self.global_tokens_per_expert += global_tokens_per_expert
627  self.ga_steps += 1
628  averated_tokens_per_expert = self.global_tokens_per_expert / self.ga_steps
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L233-L248"><code>router.py#L233-L248</code></a> (global count buffers)</summary>

```text
233  # Initialize global tokens per expert for global aux loss
234  if self.get_aux_loss_coeff("global_aux_loss") > 0:
235      self.register_buffer(
236          'global_tokens_per_expert',
237          torch.zeros(
238              self.config.num_moe_experts,
239              dtype=torch.float32,
240              device=torch.cuda.current_device(),
241          ),
242          persistent=False,
243      )
244      self.register_buffer(
245          'ga_steps',
246          torch.tensor(0, dtype=torch.float32, device=torch.cuda.current_device()),
247          persistent=False,
248      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L1121-L1125"><code>router.py#L1121-L1125</code></a> (reset per global batch)</summary>

```text
1121  def reset_global_aux_loss_tracker(self):
1122      """Reset the global aux loss tracker."""
1123      if self.global_tokens_per_expert is not None:
1124          self.global_tokens_per_expert.zero_()
1125          self.ga_steps.zero_()
```

</details>

</details>

> **Watch**
>
> 每种范围的失效方式各不相同。按序列或按 micro-batch 均衡可能阻碍领域专家的形成，从而使模型学得更差；而在 global batch 上均衡会让每块 GPU 承载的负载不均衡，从而使单步变慢。无论选哪种范围，都要在该范围上用 MaxVio 读取均衡度：按 micro-batch 用 `--save-tokens-per-expert-interval` 保存的负载计算，按 global batch 用这些负载之和计算，按序列则在离线时从路由追踪中计算（[A.1](#s-a-1)）。

> **Recommendation**
>
> 默认使用 micro-batch（`aux_loss`）。只有在需要领域专业化专家时才用 `global_aux_loss`，在 Qiu 等人的实验中单步耗时增加 5.8%<sup>[81](#note-qiu-t5)</sup>。

无论选哪种范围，均衡损失仍然通过梯度来左右路由器，而这一梯度会与 LM loss 产生的梯度竞争。能否完全不触碰梯度就均衡负载？

<a id="s-3-3-loss-free-bias"></a>

#### 无损失偏置

辅助损失修正过载专家的方式，是把路由器概率从 LM 想要的方向拉开。无损失偏置不动概率，也不借助梯度来移动负载。每个专家获得一个偏置，在 top-k 之前加到其分数上，仅用于挑选专家，而权重仍来自分数；Megatron 每步把每个偏置按固定幅度（更新速率）移动一次：负载不足的专家上调，过载的专家下调。下图演示了这一循环。在 DeepSeek-V3 的消融中，它在验证损失上与按 batch 的辅助损失相当，1B 和 3B 规模均如此<sup>[83](#note-dsv3-s453)</sup>。与辅助损失一样，它会把一部分选择改路由到 LM 自身 top-k 之外，而在“辅助损失”一节的四列玩具示例中，它改路由的选择最多。

![How to balance expert load without an auxiliary loss?](pics/figure-24.webp)

图 3.3.6 · [本地交互图](pics/interactive.html#aux-loss-free-bias) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=aux-loss-free-bias)

该图用 16 个玩具专家运行，步长远大于 Megatron 的默认值，因此少数几轮就代替了很多轮：过载的专家下调其偏置，负载不足的专家上调偏置，直到负载接近均匀；而当玩具把步长缩小到十分之一后，大步长留下的来回摆动便被抑制住。真实训练中的症结在于固定的步长，它必须与专家数量相匹配。Li 等人扫描了小 MoE 的专家数量，在 1e-3 的更新速率下，最繁忙专家的负载随之增长，在 1,024 个专家时达到均值的约 50 倍，而仅用 1e-2 的辅助损失则保持在约 7 倍以下<sup>[84](#note-slicing-f12)</sup>。在 128 个专家以上，偏置还会损害 LM 质量，作者怀疑是步长对这么多专家而言过于粗糙<sup>[85](#note-slicing-s33)</sup>。

上图中过载追踪曲线上的参考线来自同样的 1B 运行，是在每个训练 batch 上测得的，而非在验证集上：辅助损失取 1e-3 时 MaxVio 稳定在 0.72 附近，改用偏置时则稳定在 0.1 附近<sup>[86](#note-lossfree-f3)</sup>。

Megatron 的规则是能写出的最简单的一种：每一步，每个偏置都按同样的固定幅度上移或下移，无论其专家离平均负载有多远。这就是符号更新，而它并非运行该循环的唯一方式。线性更新按每个专家离平均负载的距离成比例地移动其偏置，因此严重过载的专家得到大幅修正，接近均衡的专家只得到小幅修正；而 AdamW 更新为每个专家自适应地调整步长。LongCat-Flash 采用线性更新，目标是达到其计算预算所对应的专家负载<sup>[65](#note-balance-longcat)</sup>，ZAYA1-8B 则把每个专家的负载误差送入 AdamW<sup>[87](#note-zaya1-adamw)</sup>。

这些规则还在一处更细微的地方不同：当一次更新的各步之和不为零时，所有偏置的均值会漂移。这种漂移不改变任何选择，因为给每个专家的分数加上同一个数后 top-k 保持不变，但当偏置以 bf16 存储时会损失精度；Megatron 用 fp32 保存它。Moonlight 和 Trinity Mini 通过减去各步的均值来避免漂移<sup>[88](#note-moonlight-centered),[89](#note-trinity-centered)</sup>。发布权重也以同样的方式不同：DeepSeek-V3 的偏置在各层上的均值为 2.2 至 8.0，而 Moonlight 和 ZAYA1-8B 的偏置均值为 0，LongCat-Flash 的则略低于 0<sup>[90](#note-ckpt-bias-means)</sup>。下图在同一 batch 上运行符号更新、居中符号更新、线性更新和 AdamW 更新。

![Which bias update rules drift the bias mean, and what does it cost?](pics/figure-25.webp)

图 3.3.7 · [本地交互图](pics/interactive.html#bias-update-rules) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=bias-update-rules)

该图的玩具 batch 中有少数热门专家，还有许多略低于平均负载的专家，因此大多数符号步都朝上：符号更新和 AdamW 更新抬高了偏置的均值，而居中符号更新和线性更新将其保持在零，但符号更新在每一步上的均衡效果都与居中版本一样好，因为 top-k 会忽略所有专家共享的平移。无论由哪种规则推动，偏置都只能均衡它所统计的 token。批级偏置在一个 batch 上拟合、应用到下一个 batch，因此它能让整个 batch 看起来均衡，却不能保证每条序列也均衡：单条序列仍可能堆积到少数专家上。显而易见的修法是再算一个在每条完整序列上统计的偏置，但它会用到该序列中靠后的 token，从而把未来泄漏到靠前 token 的路由中。

Chang 的因果偏置只用序列已经路由过的内容来构建这第二个偏置，从而避免了泄漏。它在每条序列开始时重置，并在每个 token 之后下调刚被选中的专家的偏置、上调其余专家的偏置，因此每个专家的偏置追踪的是它迄今被选中的量高于或低于其份额（每 token k/N）多少，某条序列中已被过度使用的专家会在其后的 token 上被压低。与批级偏置一样，它只改变哪些专家被选中，从不接受梯度训练<sup>[91](#note-chang-cdb)</sup>。下图分别用仅含全局 batch 偏置、以及在此基础上叠加来自该序列过去的因果偏置，对同一条序列进行路由。

![Can a bias balance each sequence’s expert load without future tokens?](pics/figure-26.webp)

图 3.3.8 · [本地交互图](pics/interactive.html#sequence-level-balance) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=sequence-level-balance)

所示序列在中途切换到代码。仅使用全局 batch 偏置时，其代码 token 堆积到一个专家上，尽管整个 batch 仍保持均衡；加上因果偏置后，这些代码 token 分散到更多专家上，该序列的负载也接近均匀得多。另一方面，模拟显示因果偏置会把更多选择送到路由器自身 top-k 之外的专家上，偏离路由器自己的偏好，而且支持它的证据规模很小，来自 Chang 在 nanochat 和 TinyStories 上的实验<sup>[91](#note-chang-cdb)</sup>。

已发布的模型对单条序列的处理方式各不相同。DeepSeek-V3 把偏置与此前见过的按序列辅助损失搭配，系数小到 1e-4<sup>[62](#note-dsv3-alpha)</sup>：偏置维持 batch 的均衡，这个小损失则防范单条序列内部的极端不均衡。下图在一条普通序列和一条极端序列上，比较了不加此类损失、加一个小损失与加一个大损失三种情况。

![How large a sequence-wise aux loss should complement the loss-free bias?](pics/figure-27.webp)

图 3.3.9 · [本地交互图](pics/interactive.html#sequence-wise-aux-complement) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=sequence-wise-aux-complement)

在那个玩具示例中，两个系数只是示意，并非 DeepSeek-V3 的取值：小系数能让普通序列更接近均衡，同时只让路由器移动一点，却会让极端序列堆积到一个专家上；要把这种堆积铺开，需要大系数，而这会把路由器远远推离 LM loss 偏好的路由。一条序列是 batch 级计数掩盖不均衡的一种方式，模态则是另一种。

当一个 batch 混合多种模态时，对全部 token 统计的偏置可以平衡它们的总和，而单独看某一模态的 token，仍会挤到少数几个专家上。DeepSeek-VL2 和 Kimi-VL 对全部 token 共用一个偏置<sup>[92](#note-dsvl2-bias),[93](#note-kimivl-bias)</sup>，DeepSeek-V4.1-Flash 则为每个模态各保留一个偏置<sup>[63](#note-balance-dsv41)</sup>。下图比较共用一个偏置与每模态一个偏置，后者只统计本模态的 token。

![Does one bias over all tokens balance each modality’s expert load?](pics/figure-28.webp)

图 3.3.10 · [本地交互图](pics/interactive.html#modality-split-bias) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=modality-split-bias)

该玩具把文本设定为偏向其八个专家中的四个，把图像设定为偏向另外四个，于是共用偏置平衡的是总量，各模态的盈余相互抵消，而每模态一个偏置则各自平衡本模态。拆分的代价是，偏置随后会推动每个专家都去分担每个模态的一份，偏离对图像的专门化。

要在 Megatron 中运行它，需用 `--moe-router-enable-expert-bias` 打开偏置，并用 `--moe-router-bias-update-rate` 设定其固定步长，同时使用 sigmoid 分数（`--moe-router-score-function sigmoid`），因为 Megatron 只接受 sigmoid 或 sqrt(softplus) 分数下的偏置（[`transformer_config.py#L3139-L3147`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3139-L3147)）。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L936-L939"><code>moe_utils.py#L936-L939</code></a> (bias in selection only)</summary>

```text
936  elif expert_bias is not None:
937      scores_for_routing = scores + expert_bias.float()
938      _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
939      scores = torch.gather(scores, dim=1, index=top_indices)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L209-L228"><code>router.py#L209-L228</code></a> (int64 counts, fp32 bias)</summary>

```text
209  if self.enable_expert_bias:
210      self.register_buffer(
211          'local_tokens_per_expert',
212          torch.zeros(
213              self.config.num_moe_experts,
214              # Keep token counts exact through accumulation and cross-rank reduction.
215              # Float16Module leaves integer buffers in their original dtype.
216              dtype=torch.int64,
217              device=torch.cuda.current_device(),
218          ),
219          persistent=False,
220      )
221      self.register_buffer(
222          'expert_bias',
223          torch.zeros(
224              self.config.num_moe_experts,
225              dtype=torch.float32,
226              device=torch.cuda.current_device(),
227          ),
228      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1253-L1263"><code>moe_utils.py#L1253-L1263</code></a> (sign update, exact compare)</summary>

```text
1253  # All Reduce Across TPxCPxDP group
1254  torch.distributed.all_reduce(tokens_per_expert, group=tp_dp_cp_group)
1255  num_experts = tokens_per_expert.shape[-1]
1256  total_tokens = tokens_per_expert.sum(dim=-1, keepdim=True)
1257  # Compare each tokens_per_expert value with the row average without converting the integer
1258  # counts to floating point: tokens_per_expert < total / num_experts iff
1259  # tokens_per_expert * num_experts < total.
1260  update_direction = torch.sign(total_tokens - tokens_per_expert * num_experts)
1261  updated_expert_bias = (
1262      expert_bias + update_direction.to(dtype=expert_bias.dtype) * expert_bias_update_rate
1263  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/distributed/finalize_model_grads.py#L726-L731"><code>finalize_model_grads.py#L726-L731</code></a> (update once per step)</summary>

```text
726  if config.moe_router_enable_expert_bias:
727      if pg_collection is None:
728          tp_dp_cp_group = parallel_state.get_tensor_and_data_parallel_group(
729              with_context_parallel=True
730          )
731      _update_router_expert_bias(model, config, tp_dp_cp_group=tp_dp_cp_group)
```

</details>

</details>

> **Watch**
>
> 当更新速率相对你的专家数量过粗时，负载会持续不均衡，正如“不均衡的代价”一节所示，这会使单步变慢；而在 128 个专家以上，Li 等人的扫描还观察到 LM 质量下降。你可以从两处捕捉这一问题。每个检查点都会保存 `expert_bias`，据此可以跟踪每层偏置在相邻检查点之间拉开了多大差距；`--save-tokens-per-expert-interval` 写出的 token 计数则给出每个 global batch 的 MaxVio（[A.1](#s-a-1)）。

> **Recommendation**
>
> 当均衡器几乎不能与 LM loss 相抗衡时选它：偏置完全不产生梯度，DeepSeek-V3 在 α = 1e-4 下的按序列损失所加入的梯度也很少<sup>[62](#note-dsv3-alpha)</sup>。运行时使用 sigmoid 分数，并按专家数量调整更新速率，因为在 128 个专家以上 1e-3 可能过粗<sup>[85](#note-slicing-s33)</sup>。

无论负载看起来如何，偏置都以同样的小步移动，因此要追上不断变化的路由器可能需要很多步。与其一步步逼近正确的偏置，能不能直接从当前 batch 的分数把它算出来？

<a id="s-3-3-quantile"></a>

#### 分位数

分位数均衡保留偏置，但直接求解它。对每个专家，它按 micro-batch 中各 token 对该专家的分数排序，并读出一个分位数：只有该专家目标份额的 token 能超过的那个分数。偏置由该分位数设定，而不是按固定步长移动。Jin 等人在一个 19B 参数、768 个专家的 MoE 上比较了各种均衡器，分位数均衡在 LM loss 大致相同时比符号更新更早达到均衡，平均 MaxVio 减半，不过在最后 1k 步中其 MaxVio 最终略高<sup>[94](#note-idbal-t1)</sup>。这种精度有代价：在每个 micro-batch 中，每个专家都要按自己的分数对 micro-batch 的全部 token 排序以求出分位数，即在通常的每 token top-k 之外再加一个每专家 top-k。下图并排展示符号更新与分位数均衡在同一 batch 上的运行。

![Sign update or quantile balancing: which balances expert load faster?](pics/figure-29.webp)

图 3.3.11 · [本地交互图](pics/interactive.html#quantile-balancing) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=quantile-balancing)

该玩具在每一步都路由同一个 batch，因此每个求出的偏置都在路由它当初求解所用的那些 token：最后一步之后，符号更新的负载仍不均衡，而分位数均衡在几步之内就把负载带到接近均衡。在 Megatron 中，每个 micro-batch 各自求解自己的分位数，这些解在 global batch 上取平均，用于路由下一个 batch，并可选地做指数移动平均平滑（EMA，`--moe-router-quantile-balancing-ema`）。<sup>[旁注5](#aside-5)</sup>

<a id="aside-5"></a>

> **旁注 5**　EMA 保留大部分先前的偏置，只混入每个新解的一部分，因此偏置逐步变化很慢。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L233-L247"><code>moe_utils.py#L233-L247</code></a> (top-k and per-expert quantile)</summary>

```text
233  topk_result = (scores - beta).topk(k + 1, dim=1)
234  indices = topk_result.indices[:, :-1]
235
236  if not update_beta:
237      return indices, beta
238
239  assert (num_tokens * k) % num_experts == 0, (
240      "Quantile balancing requires the number of routed assignments "
241      f"({num_tokens} tokens * top-{k}) to be divisible by "
242      f"{num_experts} experts."
243  )
244  col_target = num_tokens * k // num_experts
245  alpha = topk_result.values[:, -1:]
246  beta_local = (scores - alpha).topk(col_target + 1, dim=0).values[-1].contiguous()
247  return indices, beta_local
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/distributed/finalize_model_grads.py#L441-L457"><code>finalize_model_grads.py#L441-L457</code></a> (average, EMA, re-center)</summary>

```text
441  stacked_beta = torch.stack(qb_beta_list, dim=0)
442  local_avg_list = [
443      accum / count.clamp(min=1).to(accum.dtype)
444      for accum, count in zip(qb_beta_accum_list, qb_beta_count_list)
445  ]
446  stacked_local_avg = torch.stack(local_avg_list, dim=0)
447
448  torch.distributed.all_reduce(
449      stacked_local_avg, op=torch.distributed.ReduceOp.AVG, group=dp_cp_group
450  )
451
452  ema = config.moe_router_quantile_balancing_ema
453  stacked_new_beta = ema * stacked_beta + (1.0 - ema) * stacked_local_avg
454  stacked_new_beta = stacked_new_beta - stacked_new_beta.mean(dim=-1, keepdim=True)
455
456  for qb_beta, new_beta in zip(qb_beta_list, stacked_new_beta):
457      qb_beta.copy_(new_beta)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L256-L259"><code>router.py#L256-L259</code></a> (aux losses must be 0)</summary>

```text
256  if self.routing_type == "quantile_balancing":
257      assert not self.is_aux_loss_enabled(), (
258          "Quantile balancing handles load balance via the bias update; "
259          "aux losses must be disabled (set moe_aux_loss_coeff to 0)."
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L398-L403"><code>router.py#L398-L403</code></a> (no fusion, no group limit)</summary>

```text
398  assert (
399      not self.config.moe_router_fusion
400  ), "Quantile balancing routing does not support moe_router_fusion."
401  assert (
402      self.config.moe_router_num_groups is None and self.config.moe_router_group_topk is None
403  ), "Quantile balancing routing does not support group-limited routing."
```

</details>

</details>

Kimi K3 在整个 global batch 上运行分位数均衡，从跨 GPU 求和的直方图中读取每个专家的分位数<sup>[64](#note-balance-k3)</sup>。它放弃固定步长规则，是因为当每层的可路由专家池达到 896 个后，均衡变得更困难<sup>[64](#note-k3-qb-why)</sup>；提出分位数均衡的 Su Jianlin<sup>[95](#note-su-qb)</sup> 写道，Kimi K2 使用的是符号更新<sup>[96](#note-su-k3)</sup>。

平均是有代价的：整个全局批共享的偏置可以平衡该批次，而每个 GPU 的微批仍不均衡。Neitemeier 等人在一次 7.5B 的训练中（单一随机种子）测量了这一差距能有多大。Megatron 使用的 rank 平均分位数把全局批平衡到 MaxVio 为 0.92，而在最差的那一层，某个专家并行微批中最繁忙的专家仍拿走了约 7 倍于其公平份额的负载，即局部 MaxVio 为 5.96。求解精确的全局批分位数后，两者都降低了<sup>[97](#note-eqb-t1)</sup>。他们把局部 MaxVio 解读为分发成本的代理指标，而非实测吞吐量<sup>[98](#note-eqb-lim)</sup>。

各均衡器在吞吐量上表现如何？我们在同一模型上从初始化开始运行了五种路由器配置，使用单一随机种子，并比较它们在 120 次迭代中最后 20 次的中位吞吐量。分位数均衡达到 139 TFLOP/s，辅助损失为 125，所测试的仅偏置配置为 99。仅偏置的那次运行使用 sigmoid 分数和 1e-3 的更新率，其余四次使用 softmax。<sup>[旁注6](#aside-6)</sup>在 EMA 为 0.9 时，分位数均衡达到 121 TFLOP/s。该设置让每个新解在偏置更新中占 10% 的权重（[`transformer_config.py#L910-L913`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L910-L913)）。

<a id="aside-6"></a>

> **旁注 6**　这些运行用的是较早的 Megatron commit，其中偏置的 token 计数以 bf16 累加，因此计数可能发生舍入并翻转其偏置更新的方向；在 `d6316eb45` 上计数是精确的。

Jin 等人为分位数均衡加入了 EMA：更强的平滑让偏置在检查点之间更稳定，但在训练早期纠正负载更慢<sup>[99](#note-idbal-f5)</sup>。五次运行都绘制在下图中。

![Which balancer runs fastest, by median over iterations 101 to 120?](pics/figure-30.webp)

图 3.3.12 · [本地交互图](pics/interactive.html#router-mode-5way) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-mode-5way)

图中五次运行里，仅偏置的那次保持平坦，其余四次都在上升，其中分位数均衡在最后 20 次迭代中最快。到末尾吞吐量仍在上升，因此该排名只描述这前 120 次迭代。分位数均衡同时以五者中最高的训练 LM 损失收尾，因此仅凭吞吐量领先并不能说明它能更快训练到同等质量。

要试用分位数均衡，请设置 `--moe-router-load-balancing-type quantile_balancing`。<sup>[旁注7](#aside-7)</sup>

<a id="aside-7"></a>

> **旁注 7**　同一 flag 也接受 `sinkhorn`：Sinkhorn 在训练期间使用一种平衡指派过程为每个 token 选择专家。

> **Watch**
>
> 风险在于全局批看起来均衡，而每个 GPU 的微批并不均衡，Neitemeier 等人将此解读为更高的分发成本。要查看这一差距，用 `--save-tokens-per-expert-interval` 写出的 token 计数计算两次 MaxVio，一次按微批、一次按全局批，然后比较两者（[A.1](#s-a-1)）。

> **Recommendation**
>
> 当符号更新的偏置均衡过慢时使用它：在 768 个专家下，求解偏置比朝其方向步进达到了更低的平均 MaxVio，而 LM 损失大致相同<sup>[94](#note-idbal-t1)</sup>；并且在我们五种配置的对比中（单一随机种子），它在 120 次迭代的最后 20 次里具有最高的中位吞吐量。要围绕它的限制做规划，因为 Megatron 目前在任何辅助损失、`--moe-router-fusion` 或分组受限路由存在时都会拒绝它。

<a id="section-3"></a>

#### 观察要点

| 部分 | 症状 | 观察信号 |
| --- | --- | --- |
| 不均衡的代价 | `slow`：持有最繁忙专家的 GPU 决定了步长。 | 相对于强制均分对照运行的 TFLOP/s。 |
| 辅助损失 | `learns badly`：系数设得过高会让模型学得更差，设得过低则负载不均衡。 | 同时看 LM 损失与 MaxVio：在路由器概率平坦时，辅助损失可能看起来已平衡，而负载仍不均衡<sup>[77](#note-sigma-early)</sup>。 |
| 作用范围 | `learns badly`：按序列或按微批均衡会阻止领域专家形成。`slow`：按全局批均衡会让每个 GPU 上的负载不均衡；该步耗时长了 5.8%，主要来自这种不均衡，其中约 1% 的变慢来自通信<sup>[81](#note-qiu-t5)</sup>。 | 在你所均衡的范围上测 MaxVio：按微批或按全局批从 token 计数得到，按序列从路由追踪得到（[A.1](#s-a-1)）。 |
| 无损失偏置 | `slow`：在固定步长 1e-3 下，128 个专家时最繁忙的专家仍拿到约 20 倍于平均负载<sup>[84](#note-slicing-f12)</sup>。`learns badly`：专家数超过 128 时，该步长过于粗糙<sup>[85](#note-slicing-s33)</sup>。 | 各层中 `expert_bias` 在不同检查点之间的分布幅度，以及按全局批从 token 计数得到的 MaxVio（[A.1](#s-a-1)）。 |
| 分位数 | `slow`：用移动平均平滑偏置会使其滞后于路由器的分数。偏置由全局批共享，因此每个 GPU 的负载可能仍不均衡，如作用范围一节所述。 | 按微批的 MaxVio 与按全局批的 MaxVio 并列对照，二者均来自保存的 token 计数（[A.1](#s-a-1)），以发现全局均衡的批次掩盖了局部不均衡<sup>[97](#note-eqb-t1)</sup>。 |

本节中的每个均衡器都把 token 分散到一组在训练开始前就已固定的专家上，而我们还没有追问这组专家应当是什么样子。一层应当有多少个专家、每个专家应当多宽、其中是否应有一些能看到每个 token？

<a id="s-3-4"></a>

### 3.4 专家：多少个、多大、是否共享

![Each expert is a small MLP; a shared one runs on every token, a routed one only on the tokens that pick it.](pics/figure-31.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=5&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=5&mini=1)

一旦路由器选定了某个 token 的专家，这些专家的形态就同时决定了该层能学到什么以及运行它的成本。你需要选择一层有多少个专家、每个专家有多宽，如何控制众多小专家的网络流量，是否应让一个专家看到每个 token，以及每个专家内部运行哪种激活。

领先开源 MoE 的专家选择，另含 Nemotron 的潜在 MoE 与 ReLU²、LongCat-Flash 的可变计算量。数量与规模给出每个 token 从总数中使用的路由专家数，随后是每个专家的 FFN 宽度；共享专家单独列出。潜在维度显示投影前后 token 的宽度。“未指定上限”指已发布的配置。

| 模型 | 数量与规模 | 潜在 MoE | 共享专家 | 可变计算量 | 激活 |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V4.1-Flash<sup>[100](#note-shape-dsv41)</sup> | 384 个中取 6 个，宽度 2,304 | 全宽专家 | 1 个，宽度 2,304 | 固定 top-k，等宽 | SwiGLU，上限 10 |
| GLM-5.3<sup>[101](#note-shape-glm53)</sup> | 256 个中取 8 个，宽度 2,048 | 全宽专家 | 1 个，宽度 2,048 | 固定 top-k，等宽 | SiLU 门控；未指定上限 |
| Kimi K3<sup>[102](#note-shape-k3)</sup> | 896 个中取 16 个，宽度 3,072 | 7,168 降至 3,584；上投影前归一化 | 2 个，各宽 3,072 | 固定 top-k，等宽 | SiTU-GLU，上限 4 和 25 |
| LongCat-Flash<sup>[103](#note-shape-longcat)</sup> | 768 个中取 12 个，宽度 2,048 | 全宽专家 | 无 | 768 个中有 256 个是恒等专家：每个 token 的激活参数从 18.6B 到 31.3B，平均 27B | SiLU 门控；未指定上限 |
| MiMo-V2.6-Pro-RL<sup>[104](#note-shape-mimo26)</sup> | 384 个中取 8 个，宽度 2,048 | 全宽专家 | 无 | 固定 top-k，等宽 | SiLU 门控；未指定上限 |
| Nemotron 3 Ultra<sup>[105](#note-shape-nemotron-ultra)</sup> | 512 个中取 22 个，宽度 5,120 | 8,192 降至 2,048 | 1 个，宽度 10,240 | 固定 top-k，等宽 | ReLU² |
| Qwen3.8 2.4T-A95B<sup>[106](#note-shape-qwen38)</sup> | 512 个中取 10 个，宽度 2,048 | 全宽专家 | 1 个，宽度 2,048 | 固定 top-k，等宽 | SiLU 门控；未指定上限 |
| Step 5 Preview<sup>[107](#note-shape-step5)</sup> | 352 个中取 8 个，宽度 1,536 | 全宽专家 | 1 个，宽度 1,536 | 固定 top-k，等宽 | SwiGLU，上限 7 |

在参数预算固定的情况下，增加专家意味着把每个专家做得更窄。同样的计算量下，哪种切分能得到更好的模型？

<a id="s-3-4-count-and-size"></a>

#### 数量与规模

设想一个 MoE 层，参数和计算量的预算都固定，把它的专家切得更细：专家数量翻倍、宽度减半，同时 top-k 也翻倍，这两个预算都保持不变。图 3.4.1 画出了这个阶梯：先是粗粒度，然后是 16 个宽度为 d/2 的专家配 top-4，再是 32 个宽度为 d/4 的专家配 top-8。Liew 等人在一个总参数和激活参数都固定的 18 层模型上做了这项消融，在切到 128 个宽度为 d/4 的专家配 top-8 之前，每细化一次损失都下降，从 2.334 降到 2.297，而更细的切分没有带来进一步改善<sup>[108](#note-liew-t6)</sup>。因此在这个实验中，超过 128 个专家后继续切分不再有收益，而每一步细化仍然运行更小的 GEMM，并为每个 token 分发更多副本。

![How fine-grained should experts be, at equal parameters and compute?](pics/figure-32.webp)

图 3.4.1 · [本地交互图](pics/interactive.html#expert-granularity) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=expert-granularity)

已发布的模型处在这个阶梯的不同层级上。gpt-oss-120b 和 Trinity Large 让每个专家的宽度与模型宽度相同，分别从 128 个专家中取 top-4、从 256 个中取 top-4；Mistral Small 4 把该宽度减半，从 128 个专家中取 top-4；Qwen3.5-35B-A3B 再缩到四分之一，从 256 个专家中取 top-8<sup>[109](#note-cfg-granularity)</sup>。

从图中可以看到，拆分专家改变了专家的数量和宽度，同时保持总参数和每个 token 的计算量不变。总的瓦片面积代表参数，深色区域代表单个 token 的专家计算。你改变的是粒度。<sup>[旁注8](#aside-8)</sup>你也可以提高稀疏度：增加参数，同时保持每个 token 使用的参数数量不变。接下来比较这些额外参数的两种用法：增加路由专家，或使用按 token id 查找的 n-gram 嵌入表。

<a id="aside-8"></a>

> **旁注 8**　粒度描述你把专家容量划分得多细：粒度越细，专家越多、越窄。为保持每个 token 的计算量不变，每个 token 会使用更多更窄的专家。

![More experts or n-gram embeddings: which lowers loss more for the same parameters?](pics/figure-33.webp)

图 3.4.2 · [本地交互图](pics/interactive.html#sparse-param-budget) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=sparse-param-budget)

该图给出 LongCat 在 280M 激活参数下的对比。在专家本身已持有约 12 倍激活参数的情况下，n-gram 表比把同样的参数用于增加专家更能降低损失（在 17 倍激活参数处约低 0.01）；而在专家规模停在约 4 倍时就加入的表，从一开始就使损失变差。收益有上限：在英文验证损失上，一旦表占参数的比例略高于 40%，增加专家重新占优；从这一交叉点读出的 LongCat 规则是，放入表的参数不超过 50%<sup>[110](#note-longcat-ngram-f2)</sup>。在该对比中，扩大专家先带来收益，等专家足够大之后，接下来的一部分参数放在查找表里更有效。因此，额外参数花在哪里取决于你已有的专家容量。

两种参数用法都出现在已发布的模型中：Kimi K2 把专家池扩大到 384 个并取 top-8，LongCat-Flash-Lite 则把其 68.5B 参数中的 31.4B 放进 n-gram 嵌入表<sup>[111](#note-flashlite-ngram)</sup>。

无论你是增加更多专家，还是把现有容量划分为更窄的专家，最终形状也会影响训练速度。更窄的专家运行更小的 GEMM，对 GPU 的利用效率更低。

对稠密模型，计算最优缩放定律帮助你决定如何把固定的 FLOP 预算分配给模型规模和训练 token：模型越大，可容纳的 token 越少；模型越小，则可训练更多 token<sup>[112](#note-chinchilla-allocation)</sup>。MoE 多了一个选择。你可以在不增加每个 token 所用参数的情况下增加总参数，因此还需要选择其稀疏度。对两类模型而言，在时间限制下做选择还意味着要考虑每种配置对硬件的利用效率<sup>[113](#note-mosaic-f1)</sup>。

Sarkar 等人将拟合的损失缩放定律与训练吞吐量模型结合，比较了在固定模型 FLOPs 下使损失最小的稀疏度，以及在固定集群时间下使损失最小的稀疏度。他们对某一集群与训练窗口的预测绘制在下方<sup>[113](#note-mosaic-f1)</sup>。<sup>[旁注9](#aside-9)</sup>

<a id="aside-9"></a>

> **旁注 9**　这里的稀疏度指一个 token 未使用的参数占模型参数的比例。

![Compute-optimal or cluster-optimal: how sparse should an MoE be?](pics/figure-34.webp)

图 3.4.3 · [本地交互图](pics/interactive.html#cluster-optimal-sparsity) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=cluster-optimal-sparsity)

在他们的预测中，仅按模型 FLOPs 选择会把我们引向网格中最稀疏的模型。一旦作者把其集群上的训练速度计入，最低预测损失便移动到稀疏度更低的配置，比最稀疏者低 0.031 nats。如同稠密缩放，你需要在模型容量与可训练的 token 数量之间权衡。对 MoE 而言，提高稀疏度会降低硬件利用率，却不增加每 token 的模型 FLOPs，因此额外的容量仍可能以训练时间为代价<sup>[113](#note-mosaic-f1)</sup>。

[Megatron](https://github.com/NVIDIA/Megatron-LM) 用三个 flag 确定形状：`--num-experts` 决定专家数量，`--moe-ffn-hidden-size` 决定每个专家的宽度，`--moe-router-topk` 决定每个 token 选择多少个专家。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L262-L293"><code>experts.py#L262-L293</code></a> (grouped fc1, fc2 shapes)</summary>

```text
262  # Double the output width with gated linear unit, see https://arxiv.org/pdf/2002.05202.pdf
263  ffn_hidden_size = not_none(self.config.moe_ffn_hidden_size)
264  if self.config.gated_linear_unit:
265      ffn_hidden_size *= 2
266
267  self.linear_fc1 = submodules.linear_fc1(
268      self.num_local_experts,
269      self.input_size if self.config.moe_latent_size is None else self.config.moe_latent_size,
270      ffn_hidden_size,
271      config=self.config,
272      init_method=not_none(self.config.init_method),
273      bias=self.config.add_bias_linear,
274      skip_bias_add=False,
275      is_expert=True,
276      tp_comm_buffer_name='fc1',
277      pg_collection=pg_collection,
278      name=(name + ".linear_fc1") if name is not None else None,
279  )
280
281  if self.config.use_te_activation_func and not (submodules.activation_func is None):
282      self.activation_func = apply_module(submodules.activation_func(config=self.config))
283  else:
284      self.activation_func = self.config.activation_func
285
286  self.linear_fc2 = submodules.linear_fc2(
287      self.num_local_experts,
288      not_none(self.config.moe_ffn_hidden_size),
289      (
290          self.config.hidden_size
291          if self.config.moe_latent_size is None
292          else self.config.moe_latent_size
293      ),
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L77-L81"><code>router.py#L77-L81</code></a> (router weight N x d)</summary>

```text
77  # Initialize the gate weights.
78  # TODO: Add support for GPU initialization, which requires updating the golden values.
79  self.weight = torch.nn.Parameter(
80      torch.empty((self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32)
81  )
```

</details>

</details>

> **Watch**
>
> 专家切得过细时，每个专家的 GEMM 会小到拉低每 GPU 的 TFLOP/s；粒度选错，模型还会学得更差。要看清某种形状的代价，就把性能分析器中每个 MoE 层的 grouped-GEMM 时间，与 `--log-throughput` 给出的每 GPU TFLOP/s 对照来读。`--save-tokens-per-expert-interval` 写出的 token 计数也能显示收不到任何 token 的死专家（[A.1](#s-a-1)），但专家也可能在保留 token 的同时死亡，这时改由它的输出范数体现（[3.6](#s-3-6)）<sup>[114](#note-step35-dead)</sup>。

> **Recommendation**
>
> 在总参数与激活参数不变的前提下使用更细的专家，但存在上限：在一个 18 层模型中，损失一直下降到 128 个宽度为 d/4 的专家配 top-8，再细的切分没有带来任何收益<sup>[108](#note-liew-t6)</sup>。当小 GEMM 与 token 拷贝开始主导单步耗时，就停止继续细化。

更细的专家只在有限范围内对损失有帮助，而每细化一步，都会通过网络发送更多份每个 token 的副本。能否保留大量小专家，同时让每份副本发送更少的数据？

<a id="s-3-4-latent-moe"></a>

#### 潜在 MoE

token 的每份副本都携带其完整隐藏状态，即 d 个数，它每选中一个专家就发送一次。LatentMoE 缩小这份副本：在分发之前把每个 token 投影到更小的潜在维度 ℓ，在 ℓ 上运行专家，并在合并之后投影回原维度。每份副本从 d 缩小到 ℓ，省下的开销用来养活更多专家：在专家参数、专家计算与通信量相同的情况下，该层可以负担 α = d/ℓ 倍的专家数量，以及 α 倍大的 top-k<sup>[115](#note-latentmoe-alpha)</sup>。下图把一个标准层与它的潜在版本并排放置，专家内部的参数与计算保持不变。

![What does a smaller expert input buy you?](pics/figure-35.webp)

图 3.4.4 · [本地交互图](pics/interactive.html#latent-moe) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=latent-moe)

按瓦片绘制时，标准层从十六个专家中选出四个，每个专家接收一个全宽的 token 向量。潜在层从三十二个中选出八个，但每个只接收一半数量的数值。两者每个 token 发送的数据量相同。它们的瓦片总面积与深色面积也相等，表明专家参数与计算未变；两次投影在这些区域之外增加了工作<sup>[115](#note-latentmoe-alpha)</sup>。

这项权衡在质量上有回报吗？在 NVIDIA 的 73B-A8B 消融中，在总参数与激活参数相同的情况下，LatentMoE 在 MMLU-Pro 上的得分比标准 MoE 高 4.6 分<sup>[116](#note-latentmoe-t4)</sup>，一个小规模复现也降低了困惑度<sup>[117](#note-mhlatent-t1)</sup>。Nemotron 3 Super、Nemotron 3 Ultra 与 Kimi K3 都已采用<sup>[118](#note-cfg-latent)</sup>。作为代价，每个 token 都要经过两次 d x ℓ 投影，推理服务吞吐量在并发为 1 时低 12%，在某些并发下则略高<sup>[119](#note-latentmoe-t5)</sup>。在 Megatron 中，潜在维度由 `--moe-latent-size` 设定。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_layer.py#L304-L335"><code>moe_layer.py#L304-L335</code></a> (two projections, optional norm)</summary>

```text
304  self.fc1_latent_proj = linear_cls(
305      self.config.hidden_size,
306      self.config.moe_latent_size,
307      parallel_mode="duplicated",
308      config=self.config,
309      init_method=self.config.init_method,
310      bias=self.config.add_bias_linear,
311      skip_bias_add=False,
312      skip_weight_param_allocation=False,
313      is_expert=False,
314      name=(name + ".fc1_latent_proj") if name is not None else None,
315      **linear_gtp_kwargs,
316  )
317  if self.config.moe_use_norm_before_up_proj:
318      self.fc2_norm = TENorm(
319          config=self.config,
320          hidden_size=self.config.moe_latent_size,
321          eps=self.config.layernorm_epsilon,
322      )
323  self.fc2_latent_proj = linear_cls(
324      self.config.moe_latent_size,
325      self.config.hidden_size,
326      parallel_mode="duplicated",
327      config=self.config,
328      init_method=self.config.output_layer_init_method,
329      bias=self.config.add_bias_linear,
330      skip_bias_add=False,
331      skip_weight_param_allocation=False,
332      is_expert=False,
333      name=(name + ".fc2_latent_proj") if name is not None else None,
334      **linear_gtp_kwargs,
335  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_layer.py#L554-L556"><code>moe_layer.py#L554-L556</code></a> (project down before dispatch)</summary>

```text
554  # Project the hidden_states from hidden dimension down to latent dimension.
555  if self.config.moe_latent_size:
556      hidden_states, _ = self.fc1_latent_proj(hidden_states)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_layer.py#L662-L666"><code>moe_layer.py#L662-L666</code></a> (norm, project up after combine)</summary>

```text
662  output = self.token_dispatcher.combine_postprocess(output)
663  if self.config.moe_latent_size:
664      if self.config.moe_use_norm_before_up_proj:
665          output = apply_module(self.fc2_norm)(output)
666      output, _ = self.fc2_latent_proj(output)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L269-L269"><code>experts.py#L269-L269</code></a> (experts read ℓ)</summary>

```text
269  self.input_size if self.config.moe_latent_size is None else self.config.moe_latent_size,
```

</details>

</details>

> **Watch**
>
> 潜在 MoE 有两种出错方式：跑得慢，或激活爆炸。跑得慢时，不要只盯着通信量——全对全通信现在每份副本传的是 ℓ 个数而非 d——而要看向两次额外的投影和更小的专家 GEMM。LatentMoE 的 NVIDIA 作者提出用小 GEMM 内核以及为共享专家单独开一条流来修复<sup>[120](#note-latentmoe-opt)</sup>。激活爆炸时，正如 Kimi K3 在其 2.8 万亿参数规模上对其路由分支激活所报告的<sup>[102](#note-k3-latent)</sup>，一个可查的地方是上投影 `fc2_latent_proj` 的输出范数，你可以从 `--save-activations-interval` 的转储中离线逐层计算（[A.1](#s-a-1)）。K3 的修复是在上投影之前加一个 RMSNorm，即 `--moe-use-norm-before-up-proj`，并配合 1.0 的路由缩放因子<sup>[121](#note-cfg-k3)</sup>。

> **Recommendation**
>
> 当你想在不增加每 token 发送数据量的前提下要更多专家和更大的 top-k 时，就用潜在维度：把每份副本缩小到 ℓ = d/α 可同时获得 α 倍的专家数与 top-k<sup>[115](#note-latentmoe-alpha)</sup>，且它在同等规模下得分更高<sup>[116](#note-latentmoe-t4)</sup>，代价是两次投影。

到目前为止，每个专家都位于路由器之后，只能看到发送给它的 token。若把一个专家放到路由器之外，让它看到每一个 token，能得到什么，又是否值得它那份计算？

<a id="s-3-4-shared-experts"></a>

#### 共享专家

共享专家位于路由器之外：它处理每个 token，与 token 选中的那组路由专家并列工作。DeepSeekMoE 引入共享专家来学习通用模式，减少路由专家之间重复的知识，并为它们留出专门化的空间<sup>[122](#note-dsmoe-shared-purpose)</sup>。在其等计算量的消融中，加入共享专家改善了多数 benchmark 上的结果<sup>[123](#note-dsmoe-f3)</sup>。Qwen 的模型表明这个问题的结论有多开放：Qwen3 报告中的 Qwen3 MoE 模型去掉了它<sup>[124](#note-qwen3-moe)</sup>，Qwen3-Next 以一个 sigmoid 门控把它带了回来<sup>[125](#note-cfg-qwen3next)</sup>，而 Qwen3.5 保留了它<sup>[126](#note-cfg-qwen35)</sup>。

若以等计算量从头训练的模型的损失来衡量，收益很小且并不一致。在 Pangu Ultra MoE 和 Sun et al. 的专家阈值模型中，共享专家使损失降低约 0.01 至 0.02<sup>[127](#note-pangu-ultra-f2),[128](#note-et-t8)</sup>，而在 OLMoE 和 Li et al. 对小规模 MoE 的扫描中，它没有带来任何效果，甚至略差<sup>[129](#note-olmoe-f6),[130](#note-slicing-shared)</sup>。

共享也削弱了路由器的自由度。在 32 个专家、激活 4 个的设置下，为共享专家保留一个位置后，从其余专家中选出 3 个只有 4,495 种方式，而从全部 32 个中选出 4 个有 35,960 种方式。若改为不减少路由 top-k 而直接加入共享专家，其始终开启的 FFN 会增加每个 token 的计算量：Mellum2 在未减少路由 top-k 的情况下加入共享专家，未发现质量提升且推理更慢<sup>[131](#note-mellum2-shared)</sup>。

如果确实要加入一个共享专家，仍需决定它的输出如何与路由专家的输出混合。下图在每 token 等计算量下并列了五种设计：仅路由、固定权重的共享专家（DeepSeek-V3）<sup>[30](#note-cfg-dsv3)</sup>、带门控的共享专家（Qwen3-Next）<sup>[125](#note-cfg-qwen3next)</sup>、与路由专家联合归一化的共享专家（Inkling）<sup>[19](#note-tf-inkling)</sup>，以及并行的稠密 FFN（Grok 2）<sup>[132](#note-grok2-parallel)</sup>。

![How should shared experts be weighted against the routed experts?](pics/figure-36.webp)

图 3.4.5 · [本地交互图](pics/interactive.html#shared-expert-weight) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=shared-expert-weight)

按这种方式并列来看，固定权重的共享专家在每个 token 的权重中占据相同份额，Qwen 的门控把该份额在 0 与 50% 之间移动，Inkling 的路由器让共享专家与路由专家一起打分，从而按 token 学到该份额，而未做重归一化的并行稠密 FFN 无论路由器如何打分都占据超过一半的份额。

Megatron 的相关 flag 是 `--moe-shared-expert-intermediate-size`、`--moe-shared-expert-gate`（对其输出施加 sigmoid 门控）和 `--use-grouped-gemm-for-shared-expert`。在没有门控时，Megatron 以权重 1 加上共享专家的输出（[`moe_layer.py#L668-L669`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_layer.py#L668-L669)），而路由权重在对选中的专家做归一化后求和为路由缩放因子（[`moe_utils.py#L942-L947`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L942-L947)，[3.1](#s-3-1)）。<sup>[旁注10](#aside-10)</sup>因此共享专家占每个 token 输出权重的 1/(1 + factor)，在 factor 为 [2.5](#s-2-5) 时是 29%，factor 越大，其份额越小；GLM-4.5-Air 和 Mistral Large 3 将 factor 设为 1，于是它占一半<sup>[133](#note-cfg-glm45air),[134](#note-cfg-mistral-large3)</sup>。

<a id="aside-10"></a>

> **旁注 10**　Megatron 通过 sigmoid 路由做到这一点，或在选出 top-k 专家之后应用 softmax。对于后者，保持 `--moe-router-pre-softmax` 处于禁用状态。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/shared_experts.py#L128-L128"><code>shared_experts.py#L128-L128</code></a> (width from shared size)</summary>

```text
128  config.ffn_hidden_size = config.moe_shared_expert_intermediate_size
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/shared_experts.py#L201-L208"><code>shared_experts.py#L201-L208</code></a> (sigmoid gate on output)</summary>

```text
201  def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
202      """Forward function"""
203      output, _ = super().forward(hidden_states)
204      if self.use_shared_expert_gate:
205          logits = torch.nn.functional.linear(hidden_states, self.gate_weight)
206          gate_score = torch.nn.functional.sigmoid(logits)
207          output = output * gate_score
208      return output
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_layer.py#L668-L669"><code>moe_layer.py#L668-L669</code></a> (added at weight 1)</summary>

```text
668  if shared_expert_output is not None:
669      output = output + shared_expert_output
```

</details>

</details>

> **Watch**
>
> 要在训练中追踪共享专家对每个 token 输出的贡献有多大，可使用 [A.1](#s-a-1) 中的稀疏前向 hook，比较经过门控之后的共享分支与经过 combine 以及任何潜在上投影之后的路由分支。

> **Recommendation**
>
> 共享专家是领先 MoE 中常见的起步选择，包括 GLM-5.3、Kimi K3 和 DeepSeek V4.1 Flash<sup>[135](#note-shared-glm53),[136](#note-shared-k3),[137](#note-shared-dsv41)</sup>。MiMo-V2.6 未采用它<sup>[138](#note-shared-mimo26)</sup>。若要在等计算量下比较有与没有共享专家的情况，给它以路由专家的宽度，并用它替换一个路由位置。

无论是否共享，到目前为止每个专家的宽度都相同，每个 token 得到的 top-k 也相同，因此每个 token 得到的计算量相同。路由器能否让一些 token 少算一些、另一些多算一些，同时保持平均值不变？

<a id="s-3-4-variable-compute"></a>

#### 可变计算量

有两种设计让每 token 的计算量可以变化，而均值保持固定。LongCat-Flash 加入了零计算专家，将输入原样传递。其路由器为每个 token 从 512 个 FFN 专家和 256 条这样的恒等路径组成的池中选出 12 个专家。一个偏置调节 FFN 专家被选中的频率，目标为每 token 平均 8 个，同时允许单个 token 使用更多或更少<sup>[139](#note-longcat-budget)</sup>；该计数在预训练期间的标准差升至约 [2.5](#s-2-5)<sup>[140](#note-longcat-f3c)</sup>。小米 AI Lab 在 MoDSE（Mixture of Diverse Size Experts）中采取了不同做法：他们混合专家宽度，让路由器为每个 token 选择更大或更小的专家<sup>[141](#note-modse-f2)</sup>。下图模拟了如 Mixtral<sup>[142](#note-cfg-mixtral)</sup> 那样的同构专家，以及这两种设计下每个 token 的激活宽度。

![Can compute per token vary while the mean stays fixed?](pics/figure-37.webp)

图 3.4.6 · [本地交互图](pics/interactive.html#variable-compute-experts) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=variable-compute-experts)

在模拟中，每种设计用一个偏置将平均激活宽度保持在同构专家的水平，一些 token 获得的宽度更多，另一些更少，而每个 token 仍然填满其全部 top-k 位置，因为变化的只是落入这些位置的东西。在 LongCat-Flash 的消融中，零计算专家在同等计算量下取得了更低的损失<sup>[143](#note-longcat-f3a)</sup>。混合专家规模可以提升质量，但可能损失吞吐量。小米 AI Lab 和 Wang et al. 各自在小模型上把单个路由器置于混合规模专家之上，并报告了收益<sup>[141](#note-modse-f2),[144](#note-hmoe-3b)</sup>。Li et al. 未发现收益，但在其实验设置中专家分处两个池、每个池有固定的 top-k，因此每个 token 仍然得到相同的计算量<sup>[145](#note-slicing-pools)</sup>。在 GroveMoE 中，代价体现在推理上：其混合规模比 Qwen3-30B-A3B 慢约 30%，作者将其归因于每一层用两个独立的 MoE 内核处理这两种专家规模<sup>[146](#note-grove-infer)</sup>。

<details>
<summary>Megatron 源码</summary>

无：对 Megatron-LM 主分支（megatron/ 目录）的 grep 既找不到零计算专家，也找不到混合专家宽度；每个分组线性层只有一个 `moe_ffn_hidden_size`

</details>

> **Watch**
>
> 追踪每一层中每个 token 计算量的均值与离散程度：零计算路由下是被选中的 FFN 专家数量，混合规模路由下是被选中专家宽度之和。把均值与目标预算作比较，并记录每个专家的 token 数量，同时记录每个专家并行 rank 上的计算量与单步时间。

> **Recommendation**
>
> 从宽度统一、top-k 固定的路由专家起步，MiMo-V2.6-Pro-RL、GLM-5.3 和 Kimi K3 正是这样做的<sup>[138](#note-shared-mimo26),[135](#note-shared-glm53),[136](#note-shared-k3)</sup>。这也契合 Megatron 的分组线性层，它们只用一个 `moe_ffn_hidden_size`。

专家的数量、宽度与计算量定下来之后，每个专家内部还剩一个选择：两个投影之间的那个函数。对 MoE 而言，这个选择有多重要？

<a id="s-3-4-activation"></a>

#### 激活函数

与稠密 Transformer 一样，每个专家在其输入投影与输出投影之间使用一个激活函数，例如 DeepSeek-V3、Qwen3 和 Kimi K2 所用的 SwiGLU<sup>[147](#note-cfg-swiglu)</sup>，或者 ReLU²。在 MoE 中，还需要观察激活在各专家之间的表现：Step [3.5](#s-3-5) Flash 发现，一个或两个专家的输出范数可能急剧增长，而其余专家保持稳定，训练损失几乎不变<sup>[15](#note-step35-f4)</sup>。激活函数，以及施加于其上的任何截断，有助于控制这种增长。下图展示 SwiGLU、ReLU² 与 Expert-Specific PolyNorm 的输出如何随输入尺度上升而增长。

![Which expert activations grow with the square of the input scale?](pics/figure-38.webp)

图 3.4.7 · [本地交互图](pics/interactive.html#expert-activations) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=expert-activations)

在更大的尺度上，SwiGLU 与 ReLU² 的输出随输入尺度的平方增长，而 Expert-Specific PolyNorm 对其门控做了归一化，因此输出只线性增长。截断可以约束这种增长。两项研究在其测试设定下发现，用与不用裁剪的质量相近。在蚂蚁集团 Ling 团队的一次 7.9B MoE 消融中，带裁剪的 SwiGLU 在 17 个 benchmark 上的平均值与朴素 SwiGLU 持平<sup>[148](#note-powlu-t2)</sup>。Step [3.5](#s-3-5) Flash 的激活裁剪把离群专家的范数压了下去，损失没有可分辨的差别，不过该分支是在训练中途从无截断的那次运行接续而来的<sup>[15](#note-step35-f4)</sup>。裁剪并未消除 Ling 团队 [FP8](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=fp8_pretraining) 运行中的损失尖峰，裁剪后的 SwiGLU 只是推迟了尖峰的出现，但 77,000 步附近仍出现了一次<sup>[149](#note-powlu-f4)</sup>。下一张图在同一上限下，把输入尺度扫过朴素 SwiGLU、硬截断与 SiTU-GLU 的平滑封顶，可以看出各自如何弯折。

![Hard clamping or a smooth cap for a SwiGLU expert’s hidden units?](pics/figure-39.webp)

图 3.4.8 · [本地交互图](pics/interactive.html#activation-bounds) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=activation-bounds)

在这次扫描中，朴素 SwiGLU 最大的隐藏单元随门控输入的平方持续增长，最高到 6,862，这是 K-EXAONE 2.0 在推理时关闭截断、于最后一层测到的峰值<sup>[150](#note-kexaone-peak)</sup>；硬截断跟随它增长到上限便停在那里；SiTU-GLU 则远早于上限就弯折离开。该扫描把两者都设为在隐藏单元约为 100 处停下：硬截断的上限为 10，SiTU-GLU 的门控上限为 4、up 投影上限为 25；从大致相同的输入开始，两者几乎不再向这些单元的门控权重传递梯度。彻底替换激活函数的证据则更薄弱。Zhuo 等人的 PolyNorm 在 OLMoE-1B-7B 上把平均验证损失相对 SwiGLU 降低了 0.02<sup>[151](#note-polynorm-t2)</sup>，而 Motif 3 只在有效秩上比较其 Expert-Specific PolyNorm 与 SwiGLU<sup>[152](#note-motif3-f6a)</sup>。Kimi K3 称 SiTU-GLU 的平滑封顶比硬截断带来更好的训练表现<sup>[153](#note-k3-appb)</sup>。

在 Megatron 中，`--activation-func-clamp-value` 设定 MoE 层中 SwiGLU 的硬裁剪上限；取 10 与 DeepSeek V4.1 Flash 的上限一致<sup>[154](#note-dsv41-activation)</sup>，GigaChat [3.5](#s-3-5) 与 Hy4-preview 也使用该值<sup>[155](#note-cfg-clamp10)</sup>。Kimi K3 的平滑封顶 SiTU-GLU 对应 `--activation-func-tanh-clamp-scale 4 --activation-func-tanh-clamp-scale-linear 25`，需 [Megatron Core v0.20](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.0) 及以上；Nemotron 3 的 ReLU² 则是 `--squared-relu`<sup>[118](#note-cfg-latent)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L1100-L1118"><code>experts.py#L1100-L1118</code></a> (SiTU-GLU or clamped SwiGLU)</summary>

```text
1100  if tanh_clamp_scale is not None:
1101      intermediate_parallel = situ_glu(
1102          intermediate_parallel,
1103          tanh_clamp_scale,
1104          self.config.activation_func_tanh_clamp_scale_linear,
1105          self.config.glu_linear_offset,
1106      )
1107  else:
1108
1109      def glu(x):
1110          x_glu, x_linear = torch.chunk(x, 2, dim=-1)
1111          if (val := self.config.activation_func_clamp_value) is not None:
1112              x_glu = x_glu.clamp(min=None, max=val)
1113              x_linear = x_linear.clamp(min=-val, max=val)
1114          return self.config.activation_func(x_glu) * (
1115              x_linear + self.config.glu_linear_offset
1116          )
1117
1118      intermediate_parallel = glu(intermediate_parallel)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/activations.py#L17-L39"><code>activations.py#L17-L39</code></a> (soft clamp and SiTU-GLU)</summary>

```text
17  def tanh_soft_clamp(x: torch.Tensor, scale: float) -> torch.Tensor:
18      """Tanh Soft Clamp to precondition activation inputs."""
19      return (scale * torch.tanh(x.float() / scale)).to(x.dtype)
20
21
22  @jit_fuser
23  def situ(x: torch.Tensor, scale: float) -> torch.Tensor:
24      """Sigmoid-Tanh Unit from Kimi K3: ``s * tanh(x / s) * sigmoid(x)``"""
25      return tanh_soft_clamp(x, scale) * torch.sigmoid(x)
26
27
28  @jit_fuser
29  def situ_glu(
30      x: torch.Tensor,
31      gate_scale: float,
32      linear_scale: Optional[float] = None,
33      linear_offset: float = 0.0,
34  ) -> torch.Tensor:
35      """SiTU-GLU: ``situ(x_gate, gate_scale) * (x_linear + linear_offset)``."""
36      x_gate, x_linear = torch.chunk(x, 2, dim=-1)
37      if linear_scale is not None:
38          x_linear = tanh_soft_clamp(x_linear, linear_scale)
39      return situ(x_gate, gate_scale) * (x_linear + linear_offset)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L2993-L3013"><code>transformer_config.py#L2993-L3013</code></a> (clamp: MoE only, offset 0)</summary>

```text
2993  if (
2994      self.activation_func_clamp_value is not None
2995      and self.activation_func == F.silu
2996      and self.gated_linear_unit
2997  ):
2998      if (
2999          not math.isfinite(self.activation_func_clamp_value)
3000          or self.activation_func_clamp_value <= 0
3001      ):
3002          raise ValueError(
3003              "activation_func_clamp_value for SwiGLU must be finite and greater than zero."
3004          )
3005      if self.num_moe_experts is None:
3006          raise ValueError(
3007              "activation_func_clamp_value for SwiGLU is only supported with MoE."
3008          )
3009      if self.glu_linear_offset != 0.0:
3010          raise ValueError(
3011              "glu_linear_offset must be zero when activation_func_clamp_value "
3012              "is set for SwiGLU."
3013          )
```

</details>

</details>

> **Watch**
>
> 专家中的离群激活可能让整次训练崩溃。为捕捉它们，计算 Step [3.5](#s-3-5) Flash 的信号，即每层专家输出范数的最大值与中位数之比<sup>[156](#note-step35-ratio)</sup>，可离线地从 `--save-activations-interval` 的转储（[A.1](#s-a-1)）中算出：某个专家脱离其余专家时，该比值会上升。每次转储只保留最后一个 micro-batch 并将其拷贝到 CPU，因此采样要稀疏。

> **Recommendation**
>
> 从参考模型的激活方案出发。领先的 MoE 用不同方式约束激活：Step 5 Preview 把 SwiGLU 裁剪到 7，DeepSeek V4.1 Flash 裁剪到 10，Kimi K3 用 SiTU-GLU 的平滑封顶<sup>[107](#note-step5-activation),[154](#note-dsv41-activation),[153](#note-k3-appb)</sup>。对新架构而言，SwiGLU 是合理的基线。若专家范数发散，先测试裁剪，并在选定上限前比较训练损失与范数。

<a id="section-4"></a>

#### 观察要点

| 部分 | 症状 | 观察信号 |
| --- | --- | --- |
| 数量与规模 | `slow`：专家 GEMM 很小。部分专家也可能分不到 token。 | 性能分析器中每个 MoE 层的 grouped-GEMM 时间、每 GPU 的 TFLOP/s（`--log-throughput`），以及每个专家的 token 数（`--save-tokens-per-expert-interval`，[A.1](#s-a-1)）。 |
| 潜在 MoE | `slow`：两次额外的投影与更小的专家 GEMM 增加了时间。`blows up`：Kimi K3 报告其路由分支的激活爆炸<sup>[102](#note-k3-latent)</sup>。 | 速度方面，把两次潜在投影与更小的专家 GEMM 连同缩减后的全对全通信一起做性能分析。稳定性方面，一个可查的地方是激活转储中上投影的输出范数（`fc2_latent_proj`）（[A.1](#s-a-1)）；Kimi K3 报告了路由分支激活的增长<sup>[102](#note-k3-latent)</sup>。 |
| 共享专家 | `slow`：出现在推理阶段，即它增加计算的时候：Mellum2 发现推理更慢<sup>[131](#note-mellum2-shared)</sup>。 | 其门控之后的共享输出，与合并之后、以及潜在上投影之后的路由输出相对照，取自 [A.1](#s-a-1) 中的稀疏前向钩子。 |
| 可变计算量 | `slow`：每种专家规模各自跑自己的内核，GroveMoE 报告其推理比 Qwen3-30B-A3B 慢约 30%<sup>[146](#note-grove-infer)</sup>。 | 逐层记录所选 FFN 数量的均值与离散度，或求和后的专家宽度，并与目标计算预算对照。把每个专家的 token 计数与每个 EP rank 的计算量和步时间一并记录。 |
| 激活 | `blows up`：离群激活。 | 逐层专家输出范数的最大值与中位数之比，即 Step [3.5](#s-3-5) Flash 的信号<sup>[156](#note-step35-ratio)</sup>，取自激活转储（[A.1](#s-a-1)）。 |

本节讨论的一切都发生在单个 MoE 层内部，而模型会堆叠许多这样的层，这就引出两个我们尚未提出的问题：是否每一层都该是 MoE 层？每一层周围的模块又该如何接线？

<a id="s-3-5"></a>

### 3.5 模块布局

![Usually the MoE waits for attention’s output.](pics/figure-40.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=6&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=6&mini=1)

把模型想象成一叠模块，每个模块都是注意力之后接一个稠密 MLP 或一个 MoE 层。每个 MoE 层都通过一次全对全通信把 token 送向各自的专家再送回来，因此 MoE 层的位置决定了单步要产生多少次全对全通信，也决定了哪些层最终均衡得最差。而每个模块如何接线，则决定了每次全对全通信中有多少可以藏在注意力之后。

模型把 MoE 层放在哪里，以及如何把它们与注意力连接。稠密层数量指主干部分，不含预测模块。

| 模型 | 稠密层 | 模块接线 |
| --- | --- | --- |
| DeepSeek-V3<sup>[157](#note-layout-dsv3)</sup> | 前 3 层稠密，其余 58 层 MoE | 注意力后接 FFN |
| DeepSeek-V4.1-Flash<sup>[158](#note-layout-dsv41)</sup> | 全部 40 个模块都用 MoE | Single-Pass mHC 残差连接 |
| GLM-5.3<sup>[101](#note-layout-glm53)</sup> | 前 3 层稠密，其余 75 层 MoE | 注意力后接 FFN<sup>[18](#note-tf-glm-moe-dsa)</sup> |
| Kimi K3<sup>[159](#note-layout-k3)</sup> | 首层稠密，其余 92 层 MoE | 注意力后接 Stable LatentMoE；Attention Residuals |
| Llama 4 Maverick<sup>[160](#note-cfg-maverick)</sup> | 稠密与 MoE 交替，以稠密层起始 | 每隔一层放 MoE |
| LongCat-Flash<sup>[161](#note-layout-longcat)</sup> | 稠密 FFN 与 MoE 共存于每个宏模块内 | 捷径连接的 MoE 与后续注意力、FFN 的计算重叠 |
| MiMo-V2.6-Pro<sup>[138](#note-layout-mimo26)</sup> | 首层稠密，其余 69 层 MoE | 混合注意力模块后接 FFN |

布局上的第一个决定是究竟哪些层拥有专家，因为你可以让每一层都是 MoE、保留少数几层稠密，或让两者交替。该选哪一种？

<a id="s-3-5-dense-layers"></a>

#### 稠密层

稠密层没有路由器，也没有专家，因此不产生全对全通信。图 3.5.1 并排统计了三种布局的全对全通信次数：每层都是 MoE，如 Qwen3、gpt-oss、MiniMax M2 与 Llama 4 Scout<sup>[162](#note-cfg-moe-every)</sup>；前置稠密层；以及每隔一层 MoE。前置稠密层只替换最早的若干 MoE 层，如 DeepSeek-V3 保留前 3 层为稠密<sup>[163](#note-dsv3-dense)</sup>。而每隔一层放置 MoE 则把全对全通信减半，如 Llama 4 Maverick 让稠密层与 MoE 层交替<sup>[160](#note-cfg-maverick)</sup>。无论哪种做法，你都是用一部分 MoE 容量换取更少的全对全通信与更少的参数。

![Where should an MoE model’s dense FFN layers go?](pics/figure-41.webp)

图 3.5.1 · [本地交互图](pics/interactive.html#dense-layer-placement) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=dense-layer-placement)

该图的玩具模型刻意让路由随深度增加而更少地跟随 token id，因此它的第一层均衡得最慢：前置稠密层去掉了最慢的两层，却只砍掉 16 次全对全通信中的 4 次；而每隔一层放置 MoE 虽把全对全通信减半，却保留了第二慢的层。在 Ling 的 60 层模型中，前置稠密层的代价很小：把前 1 至 3 层改为稠密，在 FLOPs 相同时几乎不改变效率，效率杠杆接近 1<sup>[164](#note-ling-el)</sup>。

支持它们的另一个论据是均衡，而这一论据倚赖的证据较少。DeepSeekMoE 观察到第一层的均衡收敛得更慢<sup>[165](#note-dsmoe-early)</sup>，Ling 则称前置稠密层可缓解早期层的失衡<sup>[166](#note-ling-early)</sup>，不过它对这几层的消融只报告了损失<sup>[164](#note-ling-el)</sup>。后续的报道指向不同方向。有些工作让最早的几层远离学习得到的路由器：图像生成 MoE 模型 Nucleus-Image 在没有 3 层前置稠密层时会发散<sup>[167](#note-nucleus-dense)</sup>，而 DeepSeek-V4 对其前 3 个 MoE 层做哈希路由<sup>[53](#note-dsv4-s41)</sup>。

其他模型仍在那里保持路由，转而处理不均衡。Solar Open 在每一层都使用 MoE，并用序列级辅助损失修正其早层的不均衡<sup>[168](#note-solar-early)</sup>。Sigma-MoE-Tiny 将每个 token 只路由到 96 个专家中的 1 个，仅靠辅助损失时，其低层出现了崩溃：损失走了捷径，把路由器的概率压成均匀分布，而一些专家仍然几乎分不到 token。它的解决办法是在训练早期让前 8 层中每个 token 激活更多专家，然后再降回 1 个<sup>[77](#note-sigma-early)</sup>。稠密层也不总能终结这个问题：Motif 3 的前两层是稠密层，而它最早的 MoE 层在训练早期的负载均衡最差<sup>[74](#note-motif3-aux)</sup>；ERNIE 5.0 则未在其处理文本的第一层中发现严重不均衡<sup>[169](#note-ernie5-first)</sup>。

[Megatron](https://github.com/NVIDIA/Megatron-LM) 以列表形式在 [`--moe-layer-freq`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/gpt/gpt_layer_specs.py#L635-L645) 中接受该布局，每层一项，0 表示稠密、1 表示 MoE：`"([0]+[1]*15)"` 给出一层前置稠密层，`"([0,1]*8)"` 给出像 Maverick 那样稠密层在前的交替结构。该 flag 也接受整数，那种形式会把 MoE 放在第 0 层，因此 `--moe-layer-freq 2` 以 MoE 开头，而不是像 Maverick 那样以稠密层开头。稠密层的宽度取自 `--ffn-hidden-size`，与专家规模分开设置。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/gpt/gpt_layer_specs.py#L635-L645"><code>gpt_layer_specs.py#L635-L645</code></a> (integer or list pattern)</summary>

```text
635  if isinstance(config.moe_layer_freq, int):
636      moe_layer_pattern = [
637          1 if (i % config.moe_layer_freq == 0) else 0 for i in range(config.num_layers)
638      ]
639  elif isinstance(config.moe_layer_freq, list):
640      moe_layer_pattern = config.moe_layer_freq
641      assert len(moe_layer_pattern) == config.num_layers, (
642          f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
643          f"expected {config.num_layers}, "
644          f"current moe layer pattern: {config.moe_layer_freq}"
645      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/gpt/gpt_layer_specs.py#L652-L659"><code>gpt_layer_specs.py#L652-L659</code></a> (dense or MoE per layer)</summary>

```text
652  layer_specs = []
653  for layer_number in range(config.num_layers):
654      if moe_layer_pattern[layer_number] == 1:
655          layer_specs.append(moe_layer_spec)
656      elif moe_layer_pattern[layer_number] == 0:
657          layer_specs.append(dense_layer_spec)
658      else:
659          raise ValueError(f"Invalid layer pattern: {moe_layer_pattern}")
```

</details>

</details>

> **Watch**
>
> 上面的报告都在早层看到了不均衡，而在这些位置放置稠密层时，其后的第一批 MoE 层仍可能负载均衡最差，Motif 3 就是如此。要重点观察的就是这第一批 MoE 层。用 [`--moe-per-layer-logging`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_logging.py#L382-L405) 跟踪它们的辅助损失，[2.4](#s-2-4) 中的启动器会把这些逐层数值发送到 [Trackio](https://huggingface.co/docs/trackio)；再从路由追踪（[A.1](#s-a-1)）观察它们的 MaxVio。稠密层没有路由器可供观察。[z-loss](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L155-L172) 衡量的是路由器 logits 增长到多大，而不是 token 分布得有多均匀。

> **Recommendation**
>
> 当你想以很小的代价减少全对全通信次数时，可以使用前置稠密层：在 Ling 的 60 层模型中，一到三层前置稠密层在同等 FLOPs 下几乎不改变效率<sup>[164](#note-ling-el)</sup>。不要指望它们修正早层不均衡：DeepSeekMoE 和 Ling 都没有给出相关数据<sup>[165](#note-dsmoe-early),[166](#note-ling-early)</sup>，而 Motif 3 在两层稠密层之后的头几个 MoE 层中仍然出现了这种不均衡<sup>[74](#note-motif3-aux)</sup>。

你保留的每一个 MoE 层仍然要把 token 发出去再收回来，而在 MoE 模块中——MoE 运行在注意力输出之上——GPU 有相当一部分时间都在等待。能否改造模块的接线，让其中一部分通信在注意力计算时进行？

<a id="s-3-5-block-wiring"></a>

#### 模块接线

在 MoE 模块中，每次全对全通信都与两侧的计算绑定。路由器读取注意力的输出，因此在注意力完成之前分发无法开始；下一层读取 MoE 的输出，因此在合并完成之前 MoE 之后的任何工作都无法开始。[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=a3:_math_for_compute/communication_overlap) 介绍了通常如何让通信与计算重叠。

![Which block wiring overlaps the expert-parallel all-to-all with compute?](pics/figure-42.webp)

图 3.5.2 · [本地交互图](pics/interactive.html#all-to-all-overlap) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=all-to-all-overlap)

改造模块接线可以去掉其中一个依赖或两个依赖，由此释放出的通信便能与计算重叠。并行模块把相同的输入同时送入注意力和 MoE，Cohere 的 North Mini Code 和 Moondream 3 就是这样做的<sup>[170](#note-parallel-block)</sup>，于是分发在注意力计算时进行。合并更难被掩盖，因为它只能与同层内剩余的工作重叠，而在 [Megatron 的捷径模块](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L547-L593)中，这些工作就是注意力的输出投影和共享专家；两者都没有时，合并仍处于暴露状态。捷径连接的 MoE 也能掩盖合并，把它藏到旁边运行的稠密计算之后，LongCat-Flash 和 Pos-2 都是如此<sup>[171](#note-longcat-scmoe)</sup>；Pos-2 是 ScMoE（Cai 等人的捷径连接 MoE）中首选的变体<sup>[172](#note-scmoe-pos)</sup>。图 3.5.2 比较了单个微批次内这三种接线方式，在其示意性的时长中，该层未被掩盖的全对全通信占比从 MoE 模块的 33% 降到采用捷径连接时的 7%。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L102-L127"><code>shortcut_block.py#L102-L127</code></a> (attention paired with next MoE)</summary>

```text
102  compute_layer = layers[physical_index]
103  paired_type = layer_type_list[physical_index]
104  if paired_type not in SUPPORTED_SHORTCUT_PREDECESSORS:
105      raise ValueError(
106          "Shortcut MoE must be preceded by a Mamba, GDN, or supported attention layer"
107      )
108
109  supports_two_stage = (
110      isinstance(compute_layer, TwoStageAttentionLayer)
111      and compute_layer.supports_two_stage_attention()
112  )
113  if not supports_two_stage:
114      raise ValueError(
115          f"Shortcut attention layer {paired_type!r} does not support two-stage attention"
116      )
117  moe_layer = layers[physical_index + 1]
118  grouped_layers.append(
119      ShortcutMoEBlock(
120          compute_layer,
121          moe_layer,
122          overlap_a2a=config.moe_shortcut_parallel,
123          attn_local_idx=physical_index,
124          moe_local_idx=physical_index + 1,
125      )
126  )
127  physical_index += 2
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L490-L502"><code>shortcut_block.py#L490-L502</code></a> (router reads the pair's input)</summary>

```text
490  # Launch the moe_router
491  with quant_context_factory(moe_config, self.moe_layer_idx):
492      moe_hidden_states = self._read_shortcut_hidden(
493          moe_hidden_states, recompute_context=attn_recompute_context
494      )
495      route_input, route_probs = self._moe_router_preprocess(
496          shortcut_hidden=moe_hidden_states,
497          padding_mask=padding_mask,
498          packed_seq_params=moe_packed_seq_params,
499          recompute_context=attn_recompute_context,
500      )
501      if overlap:
502          self.route_ready_event.record(torch.cuda.current_stream())
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L362-L368"><code>shortcut_block.py#L362-L368</code></a> (dispatch on a side stream)</summary>

```text
362  dispatch_stream = self._get_a2a_overlap_stream()
363  dispatch_stream.wait_event(self.route_ready_event)
364  hidden_states.record_stream(dispatch_stream)
365  probs.record_stream(dispatch_stream)
366
367  with torch.cuda.stream(dispatch_stream):
368      return self.moe_layer.mlp.dispatch(hidden_states, probs)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L534-L547"><code>shortcut_block.py#L534-L547</code></a> (dispatch, experts, combine before attention ends)</summary>

```text
534  # Launch the dispatch, experts, and combine
535  with quant_context_factory(moe_config, self.moe_layer_idx):
536      dispatched_input, dispatched_probs = self._launch_dispatch(
537          route_input, route_probs, async_op=overlap
538      )
539      if overlap:
540          dispatched_input, dispatched_probs = self._wait_dispatch(
541              dispatched_input, dispatched_probs
542          )
543
544      output, _ = self.moe_layer.mlp.routed_experts_compute(
545          dispatched_input, dispatched_probs
546      )
547      combined_output = self._launch_combine(output, async_op=overlap)
```

</details>

</details>

图中的并行模块让分发与注意力重叠，而合并仍然暴露；捷径连接的 MoE 则用其周围的层掩盖了大部分分发和合并。代价落在路由器上：它现在读取的是其所重叠的计算之前的流，永远看不到该计算的输出。

模型是否因此学得更差？Cai 等人和 LongCat-Flash 团队发现其学习效果大致相当。Cai 等人在一个 LLaMA2 风格模型的每个模块中都放入 MoE，接线方式为 Pos-1，即 Megatron 实现的 ScMoE 变体，其在零样本基准上的平均成绩略高于标准的 top-2 MoE<sup>[173](#note-scmoe-t2)</sup>。在 LongCat-Flash 中，使用与不使用捷径连接的损失曲线几乎无法区分<sup>[174](#note-longcat-shortcut)</sup>。AMD 的 FarSkip-Collective 改造了模块接线，使计算在残差尚未包含最新一次通信输出时继续进行。它在 Instella-MoE 中落地，在训练 200B token 后与 MoE 模块的基准平均成绩持平<sup>[175](#note-instella-t13),[176](#note-farskip-t3)</sup>，尽管两份 AMD 报告的表格都显示它在 MMLU 和 HumanEval+ 上落后。

换来的是速度。在单个 8 GPU、通过 NVLink 互联的节点上，ScMoE 的训练速度比论文标准的 top-2 MoE 基线快 1.12 至 1.14 倍<sup>[173](#note-scmoe-t2)</sup>，Instella-MoE 的预训练吞吐量提升了 12.7%<sup>[177](#note-instella-tput)</sup>。LongCat-Flash 直接测量了未被重叠的通信本身：采用捷径连接的 MoE 后，分发与合并中未被重叠的时间占比从 25.3% 降至 8.4%<sup>[178](#note-longcat-overlap)</sup>，其实验在由 32 个加速器组成的专家并行组中进行，这些组以流水化[全收集](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=gather_%26_allgather)与[规约散射](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=scatter_%26_reducescatter)代替全对全通信。

在 Megatron 中，图中标为并行的那一行（ScMoE 的 Pos-1）对应 [`--moe-shortcut-connection`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L796-L813)，它让每个 MoE 读取紧邻其前的注意力层的输入，于是其路由器不再等待该注意力层。共享专家仍读取注意力的输出，这一细节图中该行并未画出；而路由专家在主数据流上[于注意力的核心计算之后、其输出投影之前运行](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/hybrid/shortcut_block.py#L517-L558)，正如该行中的专家紧随其注意力之后。仅改变接线本身不会带来任何重叠：只有当 `--moe-shortcut-parallel` 把全对全通信放到侧路 CUDA 流上时，它们才会重叠。合并输出上可选的额外归一化由 `--moe-shortcut-post-norm` 提供。这三个 flag 仅存在于上游 main 分支，且只在 hybrid 栈中生效，不能与 [FSDP](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L984-L990)、CUDA graphs、完全重计算或 `--moe-shared-expert-overlap` 同用。在不改动模块的前提下，Megatron 也可以把全对全通信藏到另一个微批次之后（[3.7 重叠](#s-3-7-overlap)）。

> **Watch**
>
> 未被重叠的全对全通信会让单步变慢，而追踪能显示其中有多少处于暴露状态。取一份 nsys 时间线（`--profile` 配合 `--profile-step-start` 与 `--profile-step-end`，见 [3.7 性能分析](#s-3-7-profiling)），把侧路流上的全对全内核与主数据流上的计算作对比：全对全通信独自运行的那些时段就是暴露的占比。

> **Recommendation**
>
> 当分发处于暴露状态、且你能迁移到 Megatron 的 hybrid 栈时，使用 Megatron 的捷径模块（图中标为并行的那一行）：ScMoE 的 Pos-1 设计在单个 8 GPU NVLink 节点上的训练速度比标准 top-2 MoE 快 1.14 倍<sup>[173](#note-scmoe-t2)</sup>。同时设置 `--moe-shortcut-connection` 与 `--moe-shortcut-parallel`，因为只有后者才让全对全通信重叠；并排除 FSDP、CUDA graphs、完全重计算与 `--moe-shared-expert-overlap`，它们无法与之同用。

<a id="section-5"></a>

#### 观察要点

| 部件 | 症状 | 需观察的信号 |
| --- | --- | --- |
| 稠密层 | `learns badly`：首批 MoE 层均衡不佳，或其路由崩塌。`blows up`：一个图像生成 MoE 在缺少其起始稠密层时发散<sup>[167](#note-nucleus-dense)</sup>。`slow`：每一层都是 MoE 意味着更多全对全通信。 | 稠密块之后头几个 MoE 层中的辅助损失（`--moe-per-layer-logging`）与 MaxVio（路由追踪，[A.1](#s-a-1)）。 |
| 模块接线 | `slow`：全对全通信未被计算掩盖。 | 全对全通信有多少处于暴露状态：在 nsys 时间线（[3.7 性能分析](#s-3-7-profiling)）中，把侧路流上的全对全内核与主数据流上的计算作对比。 |

路由器、均衡器、专家与模块布局都已选定，架构至此完整，剩下的是训练它。训练该从哪里开始，该用哪个优化器，又如何在出问题时察觉？

<a id="s-3-6"></a>

### 3.6 训练：起点、优化器与稳定性

![While training runs, every expert’s output norm should stay near the layer’s median.](pics/figure-43.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=7&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=7&mini=1)

训练 MoE 会引入稠密模型所没有的失效模式，而大型 MoE 背后的团队已经撞上过其中若干种。一个 Switch Transformer 在 bfloat16 下发散<sup>[40](#note-switch-t2)</sup>，六次 ST-MoE 基线运行中有两次变得不稳定<sup>[41](#note-stmoe-t4)</sup>。路由也可能崩塌到少数几个专家上，形成自我强化的不均衡<sup>[179](#note-shazeer-collapse)</sup>。是什么让这些训练失败，又该如何及早察觉自己这一次即将失败？

各模型作者报告的训练选择。初始化与优化器两列标出与本节相关的选择；MTP 列描述训练时的做法，可能与发布的推理配置不同。

| 模型 | 初始化 | 优化器 | MTP | 稳定性选择 |
| --- | --- | --- | --- | --- |
| DeepSeek-V3<sup>[163](#note-train-dsv3)</sup> | 随机初始化 | AdamW | 1 个 MTP 层 | 梯度裁剪范数为 1.0；FP8 训练期间，embedding、输出头、MoE 门控、归一化与注意力保持 BF16 或 FP32 |
| DeepSeek-V4.1-Flash<sup>[180](#note-train-dsv41)</sup> | 从零训练 | 线性权重用 Muon，归一化与非矩阵参数用 AdamW | 预训练期间主干不用 MTP；DSpark 之后单独训练 | SwiGLU 截断阈值为 10；按模态分别均衡 |
| Kimi K3<sup>[181](#note-train-k3)</sup> | 从零训练，语言与视觉从一开始就联合训练 | 矩阵参数用 Muon，注意力投影按头更新 | 1 个 MTP 层 | 权重截断、注意力输出用 FP32、归一化的 LatentMoE、SiTU-GLU 与分位数均衡 |
| LongCat-Flash<sup>[182](#note-train-longcat)</sup> | 先训练一个 14 层模型，再堆叠为 28 层 | Adam 系列，超参数按 Adam 的缩放规则迁移 | MTP 作为辅助目标 | 隐藏状态 z-loss、路由器梯度监控、Adam epsilon 取 1e-16，以及确定性计算 |
| Step [3.5](#s-3-5) Flash<sup>[183](#note-train-step35)</sup> | 未报告 | Muon，其 Polar Express 迭代在 FP16 下进行 | 3 个 MTP 头 | 梯度裁剪阈值为 1.0；专家激活截断；在监控损失的同时监控专家范数 |

第一个决定是训练的起点：从随机权重开始，还是从我们在 [2.4](#s-2-4) 已经训练好的稠密模型开始。从稠密检查点出发能换来什么，又要付出什么代价？

<a id="s-3-6-upcycling"></a>

#### Upcycling（专家升级复用）

upcycling 从一个已训练的稠密检查点出发启动 MoE：把它的 MLP 复制进专家。与稠密 MLP 同样宽的专家得到一份完整副本，较窄的专家则得到其中一片：在我们的运行中，稠密 MLP 宽 8192、专家宽 1024，[Megatron](https://github.com/NVIDIA/Megatron-LM) 把稠密 MLP 切成 8 片，并把每片复制进 64 个专家中的 8 个。无论哪种方式，MoE 都从稠密训练停下的地方开始。

复制权重之后还有第二个选择：优化器状态与学习率调度是否也一并延续。Komatsuzaki 等人让稠密训练的调度从它停下的地方继续<sup>[184](#note-sparse-upcycle-lr)</sup>，但只对视觉模型复用了优化器状态，因为在语言任务上它没有带来提升<sup>[185](#note-sparse-upcycle-opt)</sup>。Megatron 的 upcycling 步骤在第 1 次迭代保存 MoE 时不带优化器状态（[`training.py#L3069-L3083`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L3069-L3083)），因此 MoE 训练以全新的优化器和新的调度开始。

这份领先并非没有代价：它就是稠密训练已经花掉的计算量，而从零训练的运行最终会追上 upcycle 后的运行。追上所需的时间差别很大。在 OLMoE 中，从零训练在 500B token 之后追上，相当于稠密模型已训练 2T token 的 25%<sup>[186](#note-olmoe-upcycle)</sup>；而在 Komatsuzaki 等人的稀疏 upcycling 运行中，这花掉了稠密检查点 120% 的计算量<sup>[187](#note-sparse-upcycle)</sup>。下图根据 OLMoE 公开的训练日志重绘了它的对比：一个在稠密 OLMo-1B 训练 2T token 后 upcycle 而来的 MoE，对比同一个 MoE 从零训练，两者各训练 610B token。

![Upcycled vs from scratch: how long did OLMoE’s head start last?](pics/figure-44.webp)

图 3.6.1 · [本地交互图](pics/interactive.html#olmoe-upcycling) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=olmoe-upcycling)

图中，upcycle 后的运行在全部四项指标上都一开始就领先，而从零训练只是逐渐缩小差距。它的 HellaSwag 与 MMLU 准确率在 500B token 附近与 upcycle 后的运行持平，作者正是把此处定为追平点；而它的训练损失与验证损失在约 600B token 之前一直略高。

一个已训练的 MoE 也能以同样的方式扩张：复制自己的专家，而不是复制稠密 MLP。下图把一个 8 专家的 MoE 变成 16 专家的 MoE，并展示这些副本对路由的影响。

![How to initialize the new experts when growing a trained MoE](pics/figure-45.webp)

图 3.6.2 · [本地交互图](pics/interactive.html#expert-upcycling) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=expert-upcycling)

在 top-2 路由下，若每个副本都继承其原专家的路由器行，图中的精确副本会打成平手：每个 token 以相同权重同时选中一个专家及其副本，因此实际只运行了一个不同的专家，而不是两个。对副本做扰动，就能让路由器在两者之间获得梯度；随机新增专家虽能避开平手，却会把路由权重分给未经训练的专家。这三种做法都被用来扩张 MoE：Expert Upcycling 连同路由器行一起复制每个专家，从 32 个专家扩到 64 个<sup>[188](#note-expup-copy)</sup>；K-EXAONE 2.0 对每个副本施加一个随机旋转，从 128 扩到 256<sup>[189](#note-kexaone-grow)</sup>；Expert Upcycling 也测试了 Drop-Upcycling，它重新初始化每个副本的一部分权重，在其作者找到的最佳设置中是一半<sup>[190](#note-expup-drop),[191](#note-dropup-r)</sup>；EMO 则从高斯分布中抽取新专家与路由器行<sup>[192](#note-emo-init)</sup>。在 Megatron 中，从稠密检查点做 upcycling 用 `--moe-use-upcycling` 配合 `--moe-upcycling-granularity`，在本文锁定的版本上还需要 [2.5](#s-2-5) 中描述的两处本地修改。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L3043-L3083"><code>training.py#L3043-L3083</code></a> (build dense, upcycle, save)</summary>

```text
3043  if args.moe_use_upcycling:
3044      torch.distributed.barrier()
3045      assert not checkpoint_exists(args.save), (
3046          "The upcycling destination directory already exists. "
3047          "Please check if --moe-use-upcycling is mistakenly enabled. "
3048          "Upcycling should only be set for the first run when converting the dense model. "
3049          "All subsequent runs should remove this flag. "
3050      )
3051      # before changing moe related global args, save them in local variables
3052      num_experts = args.num_experts
3053      expert_model_parallel_size = args.expert_model_parallel_size
3054      moe_ffn_hidden_size = args.ffn_hidden_size
3055
3056      # set dense model related args in to global args before getting dense model
3057      args.num_experts = None
3058      args.expert_model_parallel_size = 1
3059      args.ffn_hidden_size = moe_ffn_hidden_size * args.moe_upcycling_granularity
3060
3061      # get dense model
3062      dense_model_for_upcycling = _build_model_wrapper(wrap_with_ddp=True)
3063
3064      # recover moe upcycling related args in global args before executing upcycling
3065      args.num_experts = num_experts
3066      args.expert_model_parallel_size = expert_model_parallel_size
3067      args.ffn_hidden_size = moe_ffn_hidden_size
3068
3069      # execute upcycling
3070      _, args.num_floating_point_operations_so_far = upcycling_utils.load_and_upcycle_model(
3071          load_checkpoint,
3072          unwrapped_model,
3073          dense_model_for_upcycling,
3074          load_kwargs={
3075              'model': dense_model_for_upcycling,
3076              'optimizer': None,
3077              'opt_param_scheduler': None,
3078          },
3079      )
3080      args.iteration = 1
3081      save_checkpoint(
3082          args.iteration, model, None, None, args.num_floating_point_operations_so_far
3083      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/upcycling_utils.py#L145-L178"><code>upcycling_utils.py#L145-L178</code></a> (scale, split, copy per expert)</summary>

```text
145  def _get_moe_activation_scale():
146      """
147      Calc moe activation scale factor relative to dense activation.
148      For more detail please refer to https://arxiv.org/abs/2410.07524.
149      """
150      if moe_router_pre_softmax:
151          moe_activation_scale = (expansion_rate * granularity * granularity) / moe_router_topk
152      else:
153          moe_activation_scale = granularity
154      return moe_activation_scale
155
156  def _get_weight_scale():
157      moe_activation_scale = _get_moe_activation_scale()
158      if gated_linear_unit == True:
159          scale = moe_activation_scale ** (1 / 3)
160      elif activation_func_name == ActivationFuncName.squared_relu:
161          scale = moe_activation_scale ** (1 / 3)
162      else:
163          scale = moe_activation_scale ** (1 / 2)
164      return scale
165
166  def _process_fc1_weight_param(param):
167      param = param.clone()
168      scale = _get_weight_scale()
169      param = param * scale
170      if activation_func_name == ActivationFuncName.silu and gated_linear_unit == True:
171          param_1, param_2 = torch.chunk(param, 2, dim=0)
172          params_1 = torch.tensor_split(param_1, granularity, dim=0)
173          params_2 = torch.tensor_split(param_2, granularity, dim=0)
174          params = [torch.cat([params_1[i], params_2[i]], dim=0) for i in range(granularity)]
175      else:
176          params = torch.tensor_split(param, granularity, dim=0)
177      params = params * expansion_rate
178      return params
```

</details>

在所固定的版本（d6316eb45）上，这条路径只有在我们做了两处本地修改之后才能跑通（[2.5](#s-2-5)）。请把模型传给 `load_checkpoint`，并以参数名 `ddp_model` 传入：

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/checkpointing.py#L2632-L2635"><code>checkpointing.py#L2632-L2635</code></a> (the <code>ddp_model</code> parameter)</summary>

```text
2632  def load_checkpoint(
2633      ddp_model,
2634      optimizer,
2635      opt_param_scheduler,
```

</details>

然后，在 `num_experts` 未设置的情况下从参数构建稠密模型，而不要用 `pretrain_gpt.py` 在启动时一次性创建的配置容器，这样稠密检查点才能加载进稠密模型：

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L2917-L2925"><code>training.py#L2917-L2925</code></a> (the model built from the config container)</summary>

```text
2917  def _build_model_wrapper(wrap_with_ddp: bool):
2918      if cfg_container is not None and getattr(cfg_container, "model", None) is not None:
2919          from megatron.training.utils import start_memory_history_recording
2920
2921          start_memory_history_recording(cfg_container.profiling)
2922
2923          cfg = cfg_container
2924          model_config = cfg.model
2925          builder_cls = model_config.get_builder_cls()
```

</details>

</details>

> **Watch**
>
> 一次出错的 upcycle 会丢掉它的领先优势，因此要把它与继续训练同样 token 数的稠密运行比较损失。由于专家起初是完全相同的副本，还要在它们彼此分化的过程中逐层观察 MaxVio，该指标由路由追踪离线计算（[A.1](#s-a-1)）。

> **Recommendation**
>
> 当已有稠密检查点、且 MoE 训练较短时使用它：在 OLMoE 中从零训练在相当于稠密模型训练 token 数 25% 时追上，在 Komatsuzaki 等人的运行中则花掉了其 120% 的计算量<sup>[186](#note-olmoe-upcycle),[187](#note-sparse-upcycle)</sup>。upcycling 是一种初始化，因此只在第一次运行时设置；在本文锁定的版本上，先应用 [2.5](#s-2-5) 中的两处本地修改。

无论采用 upcycling 还是从随机权重开始，都只决定了权重从哪里起步；从第一步起，由优化器决定它们往哪里走。然而每个专家只看到路由给它的 token，那么优化器是否应该把一个只拿到少量 token 的专家，推动得与一个繁忙专家同样远？

<a id="s-3-6-optimizer"></a>

#### 优化器

DeepSeek-V3 训练所用的优化器 AdamW<sup>[163](#note-dsv3-adamw)</sup> 会按每个权重自身的梯度历史来缩放其更新量，因此一个专家移动多远，取决于它的 token 所产生的那份梯度。Muon 是近期多个 MoE 用于权重矩阵的优化器，它用另一种方式确定步长。它对每次更新做正交化，把其非零奇异值推向 1，再乘以一个仅由矩阵形状决定的缩放系数，于是步长大小不再取决于其背后梯度的大小。

Megatron 对每个专家的矩阵各自独立地做正交化（[`transformer_engine.py#L2665-L2668`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/extensions/transformer_engine.py#L2665-L2668), [`transformer_config.py#L956`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L956), [`emerging_optimizers.py#L147-L149`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/optimizer/emerging_optimizers.py#L147-L149)），与 DeepSeek-V4 的做法一致<sup>[193](#note-dsv4-muon)</sup>。因此，路由器很少选中的专家也能移动与最繁忙专家相近的距离，只是沿自己的方向移动；而且即便在某一步中没有分到任何 token，它也会沿动量继续移动。下图展示了这在 49 个玩具专家上的含义，绘出的是每步更新幅度与每步 token 数的关系，分别对应 AdamW、逐专家单独应用的 Muon，以及把所有专家当作一个矩阵的 Muon。

![Does Muon update a rarely routed expert as much as the busiest one?](pics/figure-46.webp)

图 3.6.3 · [本地交互图](pics/interactive.html#muon-expert-steps) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=muon-expert-steps)

在玩具实验中，当某位专家的 token 数下降时，AdamW 下其更新量随梯度退化为噪声而缩小；把所有专家当作一个矩阵的 Muon 下，其更新量随该专家梯度的大小而缩小；而逐专家 Muon 只在最繁忙的专家那里把步长降到每步几个 token 的水平。低于该水平后，逐专家步长同样会缩小：每个 token 只给梯度增加一个方向，token 如此之少时，即使近期步骤的动量也无法填满该专家的矩阵。

该图展示的是 Muon 如何移动每个专家；至于这样能否训练出更好的 MoE，则是在完整模型上测得的。Moonlight 是一个激活参数 3B、总参数 16B 的 MoE，在相同设置下用 Muon 训练，表现显著优于用 AdamW 训练的孪生模型，比较点约在 1.2T token 处<sup>[194](#note-moonlight-t4)</sup>。

一旦用上 Muon，还剩一个采用者做法不一的选择：由哪个优化器更新路由器。DeepSeek-V4 让路由器继续用 Muon<sup>[193](#note-dsv4-muon)</sup>，而 Qwen3.8-Next 在训练早期 Muon 使路由器失稳之后，将其改为 AdamW<sup>[195](#note-qwen38-router)</sup>。Lau 与 Su 在两个小型 MoE 上比较了路由器优化器，一个形状类似 OLMoE-1B-7B，另一个是缩小版的 gpt-oss：在隐藏矩阵使用 Muon 的前提下，路由器使用 AdamW 的最终结果略差于行归一化或左谱路由器更新<sup>[196](#note-symcompat-router)</sup>。

在 Megatron 中，Muon 对应 `--optimizer muon`；若要让路由器改用 Adam，则加上 `--moe-router-skip-muon`，该选项从 [Megatron Core v0.20](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.20.0) 起提供。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/optimizer/emerging_optimizers.py#L147-L154"><code>emerging_optimizers.py#L147-L154</code></a> (which params go to Adam)</summary>

```text
147  def _is_nonlinear_or_embedding(param):
148      """True for parameters that should NOT use the emerging optimizer."""
149      return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2
150
151
152  def _is_muon_excluded(param):
153      """True for parameters that should use the scalar optimizer instead of Muon."""
154      return not getattr(param, 'use_muon', True) or _is_nonlinear_or_embedding(param)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L88-L91"><code>router.py#L88-L91</code></a> (router off Muon)</summary>

```text
88  if self.config.moe_router_skip_muon:
89      setattr(self.weight, 'use_muon', False)
90      if self.bias is not None:
91          setattr(self.bias, 'use_muon', False)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/optimizer/emerging_optimizers.py#L303-L324"><code>emerging_optimizers.py#L303-L324</code></a> (orthogonalize, then shape scale)</summary>

```text
303  if scale_shape is None:
304      size = [grad.size(-2), grad.size(-1)]
305      if partition_dim is not None:
306          size[partition_dim] *= get_pg_size(tp_group)
307  else:
308      # This overrides only the final Muon scalar; NS still uses grad's physical
309      # shape and partition metadata for its collectives.
310      size = scale_shape
311  # Only forward the kwarg when enabled; older emerging_optimizers do not
312  # accept it at all, and __init__ has already rejected use_syrk on those.
313  ns_kwargs = {"use_syrk": True} if use_syrk else {}
314  orth_grad = newton_schulz_tp(
315      grad,
316      steps=num_ns_steps,
317      coefficient_type=coefficient_type,
318      tp_group=tp_group,
319      partition_dim=partition_dim,
320      tp_mode="duplicated" if tp_mode_this_group == "blockwise" else tp_mode_this_group,
321      **ns_kwargs,
322  )
323  scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
324  return orth_grad * scale_factor * extra_scale_factor
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L1792-L1798"><code>arguments.py#L1792-L1798</code></a> (stacked experts: undefined)</summary>

```text
1792  assert not (
1793      args.use_layer_wise_distributed_optimizer and args.moe_single_grouped_weight
1794  ), (
1795      "The LayerWise distributed optimizer does not support --moe-single-grouped-weight: "
1796      "Muon semantics for a single grouped [E, N, K] expert weight are not defined. "
1797      "Disable --moe-single-grouped-weight or use Adam/DistributedOptimizer."
1798  )
```

</details>

</details>

> **Watch**
>
> 在 Muon 下，专家可能塌缩<sup>[197](#note-laguna-collapse)</sup>，而更新尺度过大会使训练发散<sup>[198](#note-mellum2-muon)</sup>。跟踪每个专家接收与产生的内容：每步每个专家的 token 数，从路由追踪离线得到（[A.1](#s-a-1)）；以及每层中最大与最小的专家输出范数，各自除以该层的中位数，由我们的一个前向 hook 得到（[A.1](#s-a-1)）。

> **Recommendation**
>
> 在有余力调优时使用 Muon。从 `--muon-extra-scale-factor 0.2` 起步，因为 Megatron 默认的 1.0 在 Mellum2 的测试中令一个稠密 7B 发散了<sup>[198](#note-mellum2-muon)</sup>；再用 `--moe-router-skip-muon` 选择路由器的优化器，采用者们两种做法都有人用。它无法与 Megatron-FSDP 或 Torch-FSDP2 一起运行。

无论优化器如何移动权重，每一步仍然只从预测下一个 token 中学习。能否通过预测更远的未来从每一步中榨出更多信号，而这又要在步时上付出什么代价？

<a id="s-3-6-mtp"></a>

#### 多 token 预测（MTP）

多 token 预测为每个额外要预测的 token 增加一个 transformer 层。该层接收主模型的隐藏状态，连同下一个 token 的 embedding，并通过共享输出头预测再下一个 token。DeepSeek-V3 在其两个测试规模上发现它在多数 benchmark 上更好，且该额外层在推理时可以丢弃<sup>[199](#note-dsv3-mtp)</sup>。下图追踪序列中一个位置经过这套连线的过程。

![How is a multi-token prediction module wired into the model?](pics/figure-47.webp)

图 3.6.4 · [本地交互图](pics/interactive.html#mtp-layer) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=mtp-layer)

在输入通路上，两个输入各自经过自己的 RMSNorm，MTP 层将它们拼接，并在其 transformer 块之前把结果从两倍隐藏维度投影回该维度。两个预测都出自同一个输出头，MTP 损失经加权后加到主损失上<sup>[199](#note-dsv3-mtp)</sup>。

该额外层会增加步时，而在[流水线并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=pipeline_parallelism)下，这部分代价集中落在一处：除非布局将它移走，Megatron 会把 MTP 层放在最后一个 stage（[`multi_token_prediction.py#L886-L905`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/multi_token_prediction.py#L886-L905)），而该 stage 已经承载了 MTP 层所复用的输出头。在我们的 256 节点运行中，带一个 MTP 层的早期步骤比不带时长约 37%，把模型摊到 8 个流水线 stage 上并未弥合这一差距。Mellum2 报告称，对一个 14B MoE 而言额外训练时间为 7%<sup>[200](#note-mellum2-mtp)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/multi_token_prediction.py#L1709-L1714"><code>multi_token_prediction.py#L1709-L1714</code></a> (hidden plus next-token embedding)</summary>

```text
1709  hidden_states = apply_module(self.hnorm)(hidden_states)
1710  hidden_states = make_viewless_tensor(
1711      inp=hidden_states, requires_grad=True, keep_graph=True
1712  )
1713  hidden_states = torch.cat((decoder_input, hidden_states), -1)
1714  hidden_states, _ = self.eh_proj(hidden_states)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/multi_token_prediction.py#L1276-L1276"><code>multi_token_prediction.py#L1276-L1276</code></a> (loss times factor over depth)</summary>

```text
1276  mtp_loss_scale = config.mtp_loss_scaling_factor / config.mtp_num_layers
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/multi_token_prediction.py#L932-L937"><code>multi_token_prediction.py#L932-L937</code></a> (no layout: last stage)</summary>

```text
932  # without custom PP layout, we only support put all of MTP layers on the last pipeline stage
933  if mtp_num_layers is not None:
934      if pp_size is None:
935          # Compatibility fallback for callers without explicit pipeline metadata.
936          pp_size = parallel_state.get_pipeline_model_parallel_world_size()
937      mtp_on_this_rank = pp_rank == pp_size - 1
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/multi_token_prediction.py#L2598-L2599"><code>multi_token_prediction.py#L2598-L2599</code></a> (detach cuts trunk gradient)</summary>

```text
2598  if self.config.mtp_detach_heads:
2599      hidden_states = hidden_states.detach()
```

</details>

</details>

这一差距的很大一部分可能来自该层所处的位置。一个流水线步骤要等它最慢的 stage，因此加到某个 stage 上的一层，会按它在该 stage 工作中所占的份额拖慢该步骤，而不是按它在整个模型中所占的小得多的份额。Ling 2.0 的团队遇到了同样的不均衡：他们测得一个 MTP 层的计算量约为标准 MoE 层的 1.7 倍，围绕它重新划分流水线后获得了 40% 的端到端收益<sup>[201](#note-ling2-mtp)</sup>。

Megatron 通过 `--mtp-num-layers` 开启 MTP，该参数给出要增加的额外深度层数；`--mtp-loss-scaling-factor` 为 MTP 损失加权：DeepSeek-V3 在前 10T token 使用 0.3，之后用 0.1<sup>[163](#note-dsv3-mtp-lambda)</sup>，Mellum2 用 0.1<sup>[200](#note-mellum2-mtp)</sup>。要选择由哪个流水线阶段承载 MTP 层（记作 `m`），请使用 `--pipeline-model-parallel-layout`。如果你只想把 MTP 层用作投机解码的草稿模型，`--mtp-detach-heads` 会断开其输入的梯度，这样 MTP 损失只训练 MTP 层，而不会影响主模型。

> **Watch**
>
> 只要开启 MTP，Megatron 就会在 lm loss 旁记录一个 `mtp_1 loss`；而 MTP 层的开销体现在别处，即单步耗时与承载它的那个流水线阶段的显存。要找出慢的阶段，用 `--timing-log-level 2 --timing-log-option all` 按流水线 rank 记录前向与反向的计算时间（[A.1](#s-a-1)）；承载 MTP 层的阶段应表现为最慢的 rank。

> **Recommendation**
>
> 当 DeepSeek-V3 报告的那种更密集的训练信号<sup>[199](#note-dsv3-mtp)</sup>值得这些单步耗时开销时，就使用它。在流水线并行下，用 `--pipeline-model-parallel-layout` 指定 MTP 层的位置，否则由最后一个阶段承载。

到目前为止，每一部分都针对各自的选择说明了需要关注什么。不过，有些故障不属于任何单一选择，并且可能从模型中的任何位置开始，那么每次训练运行都应预先具备哪些手段来捕获它们？

<a id="s-3-6-stability"></a>

#### 稳定性

MoE 训练可能显性失败，也可能隐性失败。显性失败会体现在损失上，表现为损失尖峰或变成 NaN；而隐性失败，例如路由坍缩<sup>[76](#note-lossfree-f2)</sup> 或异常专家（rogue expert）<sup>[15](#note-step35-f4)</sup>，可能让损失保持平坦。

最显性的失败也最容易捕获，因为 Megatron 默认会检查每一步的损失与梯度是否出现 NaN（[3.0](#s-3-0)）。接下来要判断的是，是否该归咎于硬件，因此检查触发时，Megatron 会重跑该步（`--rerun-mode validate_results`，同样默认开启）。第一次重跑在同一块 GPU 上进行，用以区分瞬时错误与会复现的错误。如果 NaN 复现，Megatron 会以退出码 16 退出，使任务从检查点在另一块 GPU 上重启，在那里第二次重跑用于区分故障 GPU 与确实由数据或模型产生的 NaN。

坏硬件和坏批次并不总会以 NaN 收场，因为它们也可能返回指数过大的有限损失或梯度。Megatron 用 `--check-for-spiky-loss` 和 `--check-for-large-grads` 捕获这类情况：两者都会标记超过其已见前 100 个值中最大值 10 倍的数值，在同一块 GPU 上重跑该步一次，记录该值是否复现，然后继续训练。

所有这些检查都是对已经出问题的一步做出反应。要从一开始就避免损失失控，[3.1](#s-3-1) 已经保护了路由器：使用 fp32 计算和一个压低其 logits 的 z-loss；近期的大型 MoE 也各自增加了防护。有些做法在数值增长之前就加以限制：DeepSeek-V3 和 Step [3.5](#s-3-5) Flash 裁剪梯度范数<sup>[163](#note-train-dsv3),[183](#note-train-step35)</sup>，DeepSeek-V4.1-Flash 截断专家的 SwiGLU 激活<sup>[180](#note-train-dsv41)</sup>，Step [3.5](#s-3-5) Flash 也裁剪专家激活<sup>[183](#note-train-step35)</sup>。另一些做法让最敏感的操作保持更高精度：DeepSeek-V3 在 FP8 训练期间将 embedding、输出头、MoE 门控、归一化和注意力保持在 BF16 或 FP32<sup>[163](#note-train-dsv3)</sup>，Kimi K3 将注意力输出保持在 FP32<sup>[181](#note-train-k3)</sup>。LongCat-Flash 把 z-loss 的思路推广到隐藏状态<sup>[182](#note-train-longcat)</sup>。

隐性失败可能完全不体现在损失中，因此必须从其他地方寻找。下图在健康训练旁模拟了其中三种：路由坍缩、死亡专家和异常专家。

![What to monitor in MoE training: loss, MaxVio or per-expert output norms](pics/figure-48.webp)

图 3.6.5 · [本地交互图](pics/interactive.html#moe-failure-signals) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=moe-failure-signals)

由于模拟让这三种故障下的损失都保持平坦，只有其他信号才能把它们与健康训练区分开。路由坍缩会推高 MaxVio。死亡专家会把最小的专家输出范数拉到远低于该层中位数的水平，异常专家则把最大的专家输出范数推到远高于中位数的水平——在 Step [3.5](#s-3-5) Flash 的第 45 层，该值从约中位数的 14 倍升至约 5,700 倍<sup>[15](#note-step35-f4)</sup>。损失告警阈值取比迄今最低损失高 0.1，沿用了 Qwen3.8-Next 尖峰判据的余量<sup>[202](#note-qwen38-spike)</sup>。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/pretrain_gpt.py#L263-L292"><code>pretrain_gpt.py#L263-L292</code></a> (NaN, Inf, spiky loss)</summary>

```text
263  # Check individual rank losses are not NaN prior to DP all-reduce.
264  rerun_state_machine = get_rerun_state_machine()
265  if args.check_for_nan_in_loss_and_grad:
266      rerun_state_machine.validate_result(
267          result=loss,
268          rejection_func=torch.isnan,
269          message="found NaN in local forward loss calculation",
270          tolerance=0.0,  # forward pass calculations are deterministic
271          fatal=True,
272      )
273      rerun_state_machine.validate_result(
274          result=loss,
275          rejection_func=torch.isinf,
276          message="found Inf in local forward loss calculation",
277          tolerance=0.0,  # forward pass calculations are deterministic
278          fatal=True,
279      )
280  # Check for spiky loss
281  if args.check_for_spiky_loss:
282      rerun_state_machine.validate_result(
283          result=loss,
284          rejection_func=partial(
285              rerun_state_machine.is_unexpectedly_large,
286              threshold=SPIKY_LOSS_FACTOR,
287              context="loss",
288          ),
289          message="Spiky loss",
290          tolerance=0.0,  # forward pass calculations are deterministic
291          fatal=False,
292      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/distributed/param_and_grad_buffer.py#L389-L425"><code>param_and_grad_buffer.py#L389-L425</code></a> (per-bucket grad norm checks)</summary>

```text
389  def check_grads(self, check_for_nan_or_inf, check_for_large):
390      """
391      Make sure norm of grads in bucket are not NaN prior to data-parallel
392      all-reduce / reduce-scatter.
393      """
394      rerun_state_machine = get_rerun_state_machine()
395      for i in range(len(self.buckets)):
396          grad_norm = self.buckets[i].grad_data.norm(p=2)
397          # check for NaN, Inf and unexpectedly large grads
398          if check_for_nan_or_inf:
399              rerun_state_machine.validate_result(
400                  result=grad_norm,
401                  rejection_func=torch.isnan,
402                  message=f"found NaN in local grad norm for bucket #{i} "
403                  f"in backward pass before data-parallel communication collective",
404                  tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
405                  fatal=True,
406              )
407              rerun_state_machine.validate_result(
408                  result=grad_norm,
409                  rejection_func=torch.isinf,
410                  message=f"found Inf in local grad norm for bucket #{i} "
411                  f"in backward pass before data-parallel communication collective",
412                  tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
413                  fatal=True,
414              )
415          if check_for_large:
416              rerun_state_machine.validate_result(
417                  result=grad_norm,
418                  rejection_func=partial(
419                      rerun_state_machine.is_unexpectedly_large, threshold=10, context="grads"
420                  ),
421                  message=f"found unexpected large grads in bucket #{i} "
422                  f"in backward pass before data-parallel communication collective",
423                  tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
424                  fatal=False,
425              )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/rerun_state_machine.py#L752-L766"><code>rerun_state_machine.py#L752-L766</code></a> (10x the early maximum)</summary>

```text
752  value: float = math.fabs(result.item())
753  # Ignore NaNs and Infs. They should be checked separately.
754  if math.isnan(value) or math.isinf(value):
755      return False
756
757  if resample or context not in self.large_value_counts:
758      self.large_value_counts[context] = 0
759  if self.large_value_counts[context] < num_samples:
760      self.large_value_counts[context] += 1
761      self.max_values[context] = max(self.max_values.get(context, 0.0), value)
762      if self.large_value_counts[context] == num_samples:
763          logger.warning(f"Max value for {context}: {self.max_values[context]}")
764      return False
765
766  return value >= self.max_values[context] * threshold
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/rerun_state_machine.py#L622-L694"><code>rerun_state_machine.py#L622-L694</code></a> (rerun here, then elsewhere)</summary>

```text
622  if self.state == RerunState.RERUNNING_IN_PLACE:
623      if comparison > tolerance:
624          if not fatal:
625              self.continue_requested = True
626          log_failure(
627              "First rerun: unexpected result is not reproducible within the tolerance "
628              f"({result} != {self.initial_result})",
629              fatal=fatal,
630          )
631          self._log_validation_error_to_file(
632              status=RerunValidationStatus.FIRST_RERUN_NOT_REPRODUCIBLE,
633              result=result,
634              message=message,
635          )
636          log_failure("Possible transient error!", fatal=fatal)
637
638      else:
639          if fatal:
640              self.checkpoint_requested = True
641          else:
642              self.continue_requested = True
643          # Remember the node and device we're running on so that we can check we're not
644          # rerunning on the same GPU when we resume from the checkpoint.
645          self.suspicious_node = os.uname()[1]
646          self.suspicious_device = torch.cuda.current_device()
647          self._log_validation_error_to_file(
648              status=RerunValidationStatus.FIRST_RERUN_REPRODUCIBLE,
649              result=result,
650              message=message,
651          )
652          log_failure(
653              "First rerun: unexpected result is reproducible within the tolerance "
654              f"({result} = {self.initial_result}). "
655              "Need to rerun on a different GPU to verify correctness.",
656              fatal=fatal,
657          )
658  # This is the second re-run.
659  elif self.state == RerunState.RERUNNING_FROM_CHECKPOINT:
660      # Ensure we're not on the same GPU as the first rerun.
661      node = os.uname()[1]
662      device = torch.cuda.current_device()
663      if node == self.suspicious_node and device == self.suspicious_device:
664          logger.error(
665              f"Got rescheduled on the same GPU. Need to resume again from the same "
666              f"checkpoint (node: {self.suspicious_node}, gpu: {self.suspicious_device})"
667          )
668          self.restart_again_requested = True
669      elif comparison > tolerance:
670          self._log_validation_error_to_file(
671              status=RerunValidationStatus.SECOND_RERUN_NOT_REPRODUCIBLE,
672              result=result,
673              message=message,
674          )
675          logger.warning(
676              "Second rerun: unexpected result is not reproducible on a different GPU, "
677              f"therefore was likely incorrect ({result} != {self.initial_result})"
678          )
679          log_failure("Possible persistent error!")
680          if not fatal:
681              self.continue_requested = True
... 13 more lines
```

</details>

</details>

> **Watch**
>
> 对于尖峰，通过 z-loss 观察路由器的 logits（[3.1](#s-3-1)）。让损失保持平坦的故障需要各自的信号：对路由坍缩，是逐层的 MaxVio，由路由追踪离线计算得出（[A.1](#s-a-1)），与负载均衡损失并列观察；对死亡专家和异常专家，是每层最大与最小的专家输出范数相对于该层中位数的比值，来自我们提供的一个 hook（[A.1](#s-a-1)）。

> **Recommendation**
>
> 始终使用：保留默认的 NaN 检查和 `--rerun-mode validate_results`。

<a id="section-6"></a>

#### 观察要点

| 部分 | 症状 | 需要观察的信号 |
| --- | --- | --- |
| Upcycling | `learns badly`：损失起初下降缓慢。 | 与稠密运行在相同 token 上继续训练所得的损失对比。在复制出的专家逐渐分化的同时，还要观察逐层的 MaxVio（路由追踪，[A.1](#s-a-1)）。 |
| 优化器 | `learns badly`：专家坍缩。`blows up`：正交化在 bf16 下运行，或更新幅度过大时。 | 每步每个专家分到的 token 数（路由追踪，[A.1](#s-a-1)）。逐层观察最大和最小的专家输出范数，各自与中位数之比（前向 hook，[A.1](#s-a-1)）。 |
| MTP | `slow`：某个流水线 stage 比其他 stage 更慢。`OOM`：53 层、4 个流水线 stage 的 MTP 出现显存不足。 | `mtp_1 loss` 与 LM 损失一并观察；单步时间与峰值显存；每个流水线 rank 的前向与反向计算时间（`--timing-log-level 2 --timing-log-option all`，[A.1](#s-a-1)），尤其是承载 MTP 的那个 stage<sup>[201](#note-ling2-mtp)</sup>。 |
| 稳定性 | `blows up`：NaN 与损失尖峰。`learns badly`：路由坍缩、死专家或异常专家。 | 路由器 z-loss（[3.1](#s-3-1)），ST-MoE 正是将其不稳定性追溯到路由器 logits<sup>[38](#note-stmoe-s34)</sup>。逐层观察 MaxVio（路由追踪），以及最大和最小的专家输出范数与中位数之比（[A.1](#s-a-1)）。 |

一次训练过程干净的任务，仍可能有很大一部分单步时间花在等待通信而不是计算上。MoE 单步的时间都去了哪里，其中又有多少能拿回来？

<a id="s-3-7"></a>

### 3.7 系统层面：时间花在哪里，如何拿回来

![A copy of the token travels to each GPU that holds one of its experts.](pics/figure-49.webp)

[本地交互图](pics/interactive.html#hero-anatomy-zoom&stage=8&mini=1) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=hero-anatomy-zoom&stage=8&mini=1)

每个 MoE 层都要把 token 送到各自的专家、再把它们取回来，在真实训练中这部分流量可能占用单步的大部分时间。在我们于单节点上追踪的那一步里，一半时间是无法隐藏的全对全通信，而当时路由器仍处于不均衡状态。下图放大这两次传输，即向专家分发的 dispatch 和取回的 combine，它们在节点内走 NVLink、跨节点走互连网络。

可以通过专家放置让更少的流量穿过节点间较慢的网络，并把剩下的流量隐藏到其他计算之后。可以把这部分显存开销控制在合理范围，限制每个 token 到达的节点数，并用丢弃 token 或降低精度来换取速度。每一部分都来自各自的配置，因此不要把它们的收益相加；应当把它们当作备选方案，逐一测试。

模型报告中记录的系统层面选择。并行与重叠描述的是训练；训练后量化单独标注。这些是特定于模型的实现，不是可以互换的 Megatron flag 设置。

| 模型 | 互连与重叠 | 显存与精度 | 路由约束 |
| --- | --- | --- | --- |
| DeepSeek-V3<sup>[203](#note-systems-dsv3)</sup> | EP64 跨 8 个节点；DualPipe 重叠计算与通信 | FP8 [混合精度](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=mixed_precision_training)训练；重计算 RMSNorm、MLA 上投影与 SwiGLU 输出 | 每个 token 最多 4 个目标节点；不丢弃 token |
| DeepSeek-V4<sup>[204](#note-systems-dsv4)</sup> | 融合 MoE 流水线按波次调度专家组，以重叠分发、GEMM 与合并 | 张量级检查点与选择性重计算 | 取消了 V3 的目标节点上限 |
| Kimi K3<sup>[205](#note-systems-k3),[21](#note-k3-qat)</sup> | 优化器只取本地持有的参数分片；通信与计算流水化重叠 | 避免使用全参数收集缓冲区；SFT/RL 使用 MXFP4 专家权重与 MXFP8 激活 | 发布配置中只有一个专家组<sup>[206](#note-hub-kimi-k3-route)</sup> |
| LongCat-Flash<sup>[178](#note-longcat-overlap),[207](#note-systems-longcat)</sup> | 由 32 个加速器组成的 EP 组；流水化的全收集/规约散射与捷径连接的 MoE | 使用确定性内核的 BF16 训练 | 恒等专家不需要专家通信 |

在动用这些手段之前，你需要先看清自己这一步的时间花在哪里，因为每种浪费对应的修法不同。在单节点上剖析一步，能看到什么？

<a id="s-3-7-profiling"></a>

#### 性能分析

[Megatron](https://github.com/NVIDIA/Megatron-LM) 可以为你记录任意一步的追踪。只用 `--profile` 时它记录 nsys 追踪，加上 `--use-pytorch-profiler` 则切换为 torch profiler 追踪（[`argument_utils.py#L706-L709`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/argument_utils.py#L706-L709)）。两种情况下，都由 `--profile-step-start`、`--profile-step-end` 和 `--profile-ranks` 决定追踪哪些步、哪些 rank。我们追踪的这一步来自一个 7B-A1B 的 MoE，总参数 7B，每 token 激活 1B。它的 16 层每层有 64 个专家，采用 top-8 路由，在由 8 张 H100 组成的单节点上训练。追踪它只花了一个短任务，该任务追踪第 4 次迭代，启动后约六分钟内就已跑过该迭代。下面的图拆解了这一步，并对其追踪做了标注。

![Where does the time go in one MoE training step?](pics/figure-50.webp)

图 3.7.1 · [本地交互图](pics/interactive.html#step-breakdown) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=step-breakdown)

![What does a profiler trace of one MoE training step show?](pics/figure-51.webp)

图 3.7.2 · [本地交互图](pics/interactive.html#annotated-trace) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=annotated-trace)

全对全通信占了那一步的一半时间，但这一半里有多少是网络真的在搬数据？当某张 GPU 上的专家分到的 token 比其他 GPU 多时，这张 GPU 的专家计算会收尾得更晚，NVIDIA 的 Megatron Core 团队报告说其他 rank 随后会在同步点等它<sup>[208](#note-mcore-s437)</sup>。在 MoE 层里，全对全通信可能就是这样的同步点之一，因此它在追踪里占的时间有一部分是在等待，而不是在搬数据。我们这一步的负载均衡损失为 [3.2](#s-3-2)（1 表示均衡），所以其路由器仍不均衡。同一配置的另一次运行把路由强制设为均匀，同一个迭代跑快了 40%。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L4955-L4982"><code>training.py#L4955-L4982</code></a> (torch profiler window per rank)</summary>

```text
4955  if (
4956      cfg.profiling.use_pytorch_profiler
4957      and (len(cfg.profiling.profile_ranks) == 0 or
4958           torch.distributed.get_rank() in cfg.profiling.profile_ranks)
4959  ):
4960      if cfg.profiling.pytorch_profiler_collect_chakra:
4961          et_dir = Path(f"{cfg.logger.tensorboard_dir}/../chakra")
4962          et_dir.mkdir(parents=True, exist_ok=True)
4963          et = torch.profiler.ExecutionTraceObserver().register_callback(f"{et_dir}/rank-{torch.distributed.get_rank()}.json.gz")
4964      else:
4965          et = None
4966      def trace_handler(p):
4967          profile_dir = Path(f"{cfg.logger.tensorboard_dir}/../torch_profile")
4968          profile_dir.mkdir(parents=True, exist_ok=True)
4969          p.export_chrome_trace(f"{profile_dir}/rank-{torch.distributed.get_rank()}.json.gz")
4970      prof = torch.profiler.profile(
4971          schedule=torch.profiler.schedule(
4972              wait=max(cfg.profiling.profile_step_start - 1, 0),
4973              warmup=1 if cfg.profiling.profile_step_start > 0 else 0,
4974              active=cfg.profiling.profile_step_end - cfg.profiling.profile_step_start,
4975              repeat=1,
4976          ),
4977          on_trace_ready=trace_handler,
4978          record_shapes=cfg.profiling.pytorch_profiler_collect_shapes,
4979          with_stack=cfg.profiling.pytorch_profiler_collect_callstack,
4980          execution_trace_observer=et,
4981      )
4982      prof.start()
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L5041-L5053"><code>training.py#L5041-L5053</code></a> (nsys start at step)</summary>

```text
5041  if ((cfg.profiling.use_nsys_profiler or cfg.profiling.use_pytorch_profiler)
5042      and (len(cfg.profiling.profile_ranks) == 0 or
5043           torch.distributed.get_rank() in cfg.profiling.profile_ranks)):
5044      # Enable NVTX range when profiling starts and nvtx_ranges is set.
5045      if iteration == cfg.profiling.profile_step_start and cfg.profiling.nvtx_ranges:
5046          configure_nvtx_profiling(True)
5047      if cfg.profiling.use_pytorch_profiler:
5048          prof.step()
5049      elif iteration == cfg.profiling.profile_step_start:
5050          torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
5051          if cfg.profiling.record_shapes:
5052              nsys_nvtx_context = torch.autograd.profiler.emit_nvtx(record_shapes=cfg.profiling.record_shapes)
5053              nsys_nvtx_context.__enter__()
```

</details>

</details>

在你自己的运行里，先看 [3.2](#s-3-2) 中的均衡信号。MaxVio 由 `--save-tokens-per-expert-interval` 写出的各专家 token 计数算出，显示负载在专家之间有多不均衡。把每块 GPU 上各专家的计数加总，就能看出哪个 rank 收到的 token 最多，因而也是其他 rank 最可能在等待的那个。要判断这种不均衡让全对全通信多花了多少时间，用 `--moe-router-force-load-balancing` 重新做一次追踪，它把路由器的 logits 换成随机值，使每个专家分到大致相同的负载（[`router.py#L1185-L1187`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L1185-L1187)）。如果强制均衡后全对全通信缩短，说明不均衡正在消耗本可通过更好的负载均衡（[3.3](#s-3-3)）夺回的时间，而剩下的主要就是传输本身，本节余下部分处理的正是它。

追踪还能显示哪些 MoE 内核值得融合。分发之前，Megatron 会重排 token，使每个专家的 token 排在一起（[`token_dispatcher.py#L668-L682`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/token_dispatcher.py#L668-L682)），合并之后再恢复原有顺序（[`#L893-L900`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/token_dispatcher.py#L893-L900)）。启用 `--moe-permute-fusion` 后，做这件事的 permute 与 copy 内核占步骤的比例从 11.45% 降到 7.14%，步骤时间下降 [3.3](#s-3-3)%。

> **Watch**
>
> 用步骤时间或 TFLOP/s 来评判每一项改动。追踪随后会说明数字为何变化：读一读全对全通信在该步骤中暴露出来的占比。

> **Recommendation**
>
> 每换一份新配置就用一次：在你要运行的节点数上追踪一个步骤。如果全对全通信在其中占比很大，检查 MaxVio 并用 `--moe-router-force-load-balancing` 重新追踪：若全对全通信缩短，先修负载均衡（[3.3](#s-3-3)）；若没有缩短，就着手下文的互连与重叠。如果 permute 与 copy 内核占比很大，试试 `--moe-permute-fusion`。

我们追踪的这个步骤把全对全通信留在了单个节点内、跑在 NVLink 上，而规模更大的运行并不总能如此。当一个专家并行组跨两个节点、其全对全通信必须穿越两个节点之间的网络时，这个步骤会怎样？

<a id="s-3-7-interconnect"></a>

#### 互连

跨节点时，全对全通信离开 NVLink，改走集群的网络结构，例如 InfiniBand 或 AWS 的 EFA，因此首先要确认的是 [NCCL](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=nccl) 到底有没有用上这套网络结构。即使请求了这套网络结构，NCCL 也可能回退到普通 TCP socket：我们有两次运行设置了 `FI_PROVIDER=efa` 并指定了 OFI 插件，NCCL 仍然记录 “Using network Socket”，运行速度比我们在 EFA 上的 EP16 运行慢约 25 倍。下图按顺序列出了我们尝试过的设置。

![Does NCCL actually use the interconnect you configured?](pics/figure-52.webp)

图 3.7.3 · [本地交互图](pics/interactive.html#efa-settings) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=efa-settings)

图中，只有当主机的 RDMA 库在库路径中排在前面时，NCCL 才用上了 EFA；按路径或按名称指定插件，都让它停留在 socket 上。网络结构可用之后，剩下的可选项就是专家并行规模，即 `--expert-model-parallel-size`，它决定全对全通信需要走多远。在专家张量并行度为 1、使用默认 rank 顺序时，Megatron 用连续的 rank 组成每个 EP 组（[`parallel_state.py#L921-L929`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/parallel_state.py#L921-L929)）。能整除单节点 GPU 数的 EP 规模因此把全对全通信留在该节点内、跑在 NVLink 上，更大的规模则把它分散到多个节点。我们的节点各含八块 H100，因此下图比较单节点内的 EP8 与跨两个节点的 EP16。

![Expert parallelism: inside one node or across two?](pics/figure-53.webp)

图 3.7.4 · [本地交互图](pics/interactive.html#ep-placement) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=ep-placement)

分散到两个节点后，即使 EFA 正常工作，EP16 的运行速度也比单节点内的 EP8 低 59%，不过这两次运行所用的节点也不相同，每个步骤累积的微批次数同样不同。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/parallel_state.py#L920-L930"><code>parallel_state.py#L920-L930</code></a> (expert grid, EP after TP)</summary>

```text
920  expert_order = _inject_gtp_remat_axis(order, after="ep")
921  expert_decoder_rank_generator = RankGenerator(
922      tp=expert_tensor_parallel_size,
923      ep=expert_model_parallel_size,
924      dp=expert_data_parallel_size,
925      pp=pipeline_model_parallel_size,
926      cp=1,
927      order=expert_order,
928      rank_offset=rank_offset,
929      gtp_remat=expert_gtp_remat_size,
930  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/parallel_state.py#L1419-L1428"><code>parallel_state.py#L1419-L1428</code></a> (consecutive ranks form EP)</summary>

```text
1419  for ranks in expert_decoder_rank_generator.get_ranks('ep'):
1420      group = create_group(
1421          ranks,
1422          timeout=timeout,
1423          pg_options=get_nccl_options("ep", nccl_comm_cfgs),
1424          group_desc="EXPERT_MODEL_PARALLEL_GROUP",
1425      )
1426      if rank in ranks:
1427          _EXPERT_MODEL_PARALLEL_GROUP = group
1428          _EXPERT_MODEL_PARALLEL_RANKS = ranks
```

</details>

</details>

> **Watch**
>
> 回退到 socket 让我们的两节点运行慢了上面那个倍数，因此先查启动日志。设置 `NCCL_DEBUG=INFO` 后，NCCL 会打印 “Using network” 以及它选用的传输方式。你希望那里出现自己所用网络结构的传输方式，例如 EFA 上 OFI 插件对应的 Libfabric，而 “Using network Socket” 意味着回退。确认网络结构无误后，用 [nccl-tests](https://github.com/NVIDIA/nccl-tests) 比较节点内与跨节点的 alltoall 总线带宽（[2.1](#s-2-1)）。然后在能装进单节点的 EP 规模与跨两个节点的 EP 规模上，分别测量每块 GPU 的 TFLOP/s。

> **Recommendation**
>
> 当模型能装下时，在单节点内使用[专家并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=expert_parallelism)：从这里起步，按[数据并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=data_parallelism)副本增加节点，并在定稿前于你的节点数上对两种部署方式计时。

即使互连工作正常，穿越它的 token 仍处在关键路径上，GPU 只能等待。在 token 传输途中，GPU 是否还有别的工作可做？

<a id="s-3-7-overlap"></a>

#### 重叠

我们已在 [3.5 模块接线](#s-3-5-block-wiring) 中看到，改变架构如何把全对全通信藏进单个微批次内部。并行模块可以在注意力计算时执行分发，捷径连接的 MoE 也能把合并藏到旁边运行的稠密计算之后。但改接线会改变路由器看到的内容，而你也许不想动一个已经定下来的架构。不改接线，暴露出来的全对全通信很难在单个微批次内被掩盖。不过一个训练步骤会运行许多微批次，在梯度求和之前，一个微批次的工作并不需要等另一个。

Megatron 借鉴了这项工作：`--overlap-moe-expert-parallel-comm` 让一个微批的前向与另一个微批的反向并行执行，于是一个微批的全对全通信就被另一个微批的计算遮住（[`model_parallel_config.py#L349-L352`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/model_parallel_config.py#L349-L352)）。流水线调度同样把一个微批的前向与另一个微批的反向配对，正如 [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=zero_bubble_and_dualpipe) 所述，而 DeepSeek-V3 的 DualPipe 正是用这种配对来隐藏其全对全通信<sup>[209](#note-dsv3-dualpipe)</sup>。下图画出了一个 MoE 层在有、无这种交错时的情形。

![How does interleaving two micro-batches hide dispatch and combine?](pics/figure-54.webp)

图 3.7.5 · [本地交互图](pics/interactive.html#combined-1f1b) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=combined-1f1b)

按一个微批接一个微批的方式绘制时，该层让全部四个全对全通信都暴露在外。交错绘制的版本还设置了 `--delay-wgrad-compute`，Megatron 的 MoE 指南将其与重叠搭配使用（[`README.md#L434`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/README.md?plain=1#L434)）。该 flag 推迟计算权重梯度，因此反向分发只等待专家的输入梯度，并在该微批自身延迟的专家权重梯度下运行（[`model_chunk_schedule_plan.py#L266-L268`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/common/model_chunk_schedule_plan.py#L266-L268)），而另外三个全对全通信则在另一个微批的计算下运行。在我们的运行中，只设置该重叠 flag，重叠就在两个节点上把吞吐量最多提升了 35%。它也要付出显存的代价：rank 0 多预留了 5 到 10 GB，而其峰值已分配显存几乎没变。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/combined_1f1b.py#L54-L67"><code>combined_1f1b.py#L54-L67</code></a> (one forward beside one backward)</summary>

```text
54  """Scheduler for 1f1b with no pipelining.
55
56  This function schedules micro-batches in a way that the forward pass of Transformer layers
57  for one micro-batch runs in parallel with the backward pass of another.
58  Each layer's forward and backward operations are co-scheduled to maximize the overlap of
59  their computations and communications.
60  EP A2A in forward step is hidden by the attention/mlp computation in the backward step,
61  and vice versa.
62  Assuming we have 4 microbatches, the schedule is as follows:
63  Phases 0: 1st microbatch forward
64  Phases 1: 1st microbatch backward + 2nd microbatch forward
65  Phases 2: 2nd microbatch backward + 3rd microbatch forward
66  Phases 3: 3rd microbatch backward + 4th microbatch forward
67  Phases 4: 4th microbatch backward
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/models/common/model_chunk_schedule_plan.py#L226-L294"><code>model_chunk_schedule_plan.py#L226-L294</code></a> (dispatch hidden behind MLP backward)</summary>

```text
226  def run(f_layer, b_layer, f_input=None, b_grad=None, is_last_layer_in_bwd=False):
227      """Schedule one-forward-one-backward operations for a single transformer layer.
228
229      This function interleaves forward and backward operations, overlapping the communications
230      (dispatch or combine) of one with the computations (pre_dispatch or mlp) of the other
231      to maximize parallelism and efficiency.
232
233      When f_layer and b_layer are not None, forward and backward pass are overlapped as follows:
234      comm_stream: combine_bwd       | dispatch_fwd->dispatch_bwd  | combine_fwd
235      comp_stream: pre_dispatch_fwd  | mlp_bwd->mlp_bwd_dw->mlp_fwd| pre_dispatch_bwd
236      For MTP, mtp_post_process_fwd is executed after the combine_fwd in the comp_stream,
237      and mtp_post_process_bwd is executed before the combine_bwd in the comp_stream.
238
239      Args:
240          f_layer (TransformerLayerSchedulePlan): Forward layer (for current microbatch)
241          b_layer (TransformerLayerSchedulePlan): Backward layer (for previous microbatch)
242          f_input (Tensor): Input for forward computation
243          b_grad (Tensor): Gradient for backward computation
244          is_last_layer_in_bwd (bool):
245              Whether the current layer is the last layer in the backward pass.
246
247      Returns:
248          Functions or values for next iteration's computation
249      """
250
251      if b_layer is not None:
252          b_grad = b_layer.mtp_post_process.backward(b_grad)
253          b_grad = b_layer.moe_combine.backward(b_grad)
254
255      if f_layer is not None:
256          with f_layer.get_low_precision_context():
257              f_input = f_layer.pre_dispatch_computation.forward(f_input)
258
259      if b_layer is not None:
260          b_grad = b_layer.mlp.backward(b_grad)
261
262      if f_layer is not None:
263          with f_layer.get_low_precision_context():
264              f_input = f_layer.moe_dispatch.forward(f_input)
265
266      if b_layer is not None:
267          b_layer.mlp.backward_dw()
268          b_grad = b_layer.moe_dispatch.backward(b_grad)
269
270      if b_layer is not None and b_layer.config.ep_overlap_early_attn_memory_release:
271          b_grad = b_layer.pre_dispatch_computation.backward(b_grad)
272
273      if f_layer is not None:
274          with f_layer.get_low_precision_context():
275              f_input = f_layer.mlp.forward(f_input)
276
277      if f_layer is not None:
278          with f_layer.get_low_precision_context():
279              f_input = f_layer.moe_combine.forward(f_input)
280
281      if b_layer is not None and not b_layer.config.ep_overlap_early_attn_memory_release:
282          b_grad = b_layer.pre_dispatch_computation.backward(b_grad)
283
284      if f_layer is not None:
285          with f_layer.get_low_precision_context():
... 9 more lines
```

</details>

</details>

> **Watch**
>
> 在开启重叠前后记录每 GPU 的 log TFLOP/s（`--log-throughput`），只有单步确实变快时才保留该重叠。然后查看追踪，确认哪些全对全通信与计算发生了重叠。

> **Recommendation**
>
> 在全对全通信暴露且显存允许时使用：加上 `--overlap-moe-expert-parallel-comm --delay-wgrad-compute`，这是 Megatron 的 MoE 指南推荐的一对（[`README.md#L434`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/README.md?plain=1#L434)），而不是 `--moe-shared-expert-overlap`。`--delay-wgrad-compute` 仅在开启重叠且使用 Transformer Engine 层时才能运行（[`transformer_config.py#L3631-L3635`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3631-L3635), [`arguments.py#L1956-L1958`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L1956-L1958)）。使用流水线并行时，重叠还需要虚拟流水线阶段（[`transformer_config.py#L3565-L3599`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3565-L3599)）。

重叠赢回了时间，却付出了显存。如何在不再次让出这些时间的前提下，把一次运行的显存控制在合理范围内？

<a id="s-3-7-memory"></a>

#### 显存

MoE 通过两条途径改变显存占用：权重和激活。其权重保存全部专家，尽管每个 token 只使用其中 k 个，而专家并行把这些专家分散开，使每块 GPU 只保留属于自己的那些。其激活——层为反向传播保留的中间结果——随 top-k 增长。调度器为每个被选中的专家复制一份 token 的隐藏状态（[`token_dispatcher.py#L559`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/token_dispatcher.py#L559)），而每一份副本都保留自己的专家激活，因此专家收到更多 token 的 GPU 也持有更多激活。

通常的答案是激活重计算：在前向结束后丢弃激活，在反向需要时再重建。[Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=activation_recomputation) 介绍了它的两种经典形式：对每一层做完全重计算，以及对注意力做选择性重计算。完全重计算会把每层的前向跑两遍，在微批为 2 时让我们损失了 24% 的吞吐量，而 [3.7 重叠](#s-3-7-overlap) 中的重叠需要将其关闭（[`transformer_config.py#L3579-L3581`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3579-L3581)）。

更精细的做法，从层内每个模块为反向保存了什么出发。其中一些张量重建起来很便宜，例如归一化的输出和专家激活函数的输出，只需几个逐元素操作。另一些则很大且重算代价高：进入注意力的 query、key 和 value，以及进入专家第一个矩阵乘法的已分发 token——每个 token 的 k 份副本。Megatron 对这两类区别对待<sup>[210](#note-mcore-fgo-doc)</sup>，下一张图标出了它的每个选项作用于哪个已保存张量。

![Which saved tensor does each offload and recompute option act on?](pics/figure-55.webp)

图 3.7.6 · [本地交互图](pics/interactive.html#offload-recompute-map) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=offload-recompute-map)

蓝色标签是重计算选项。Megatron 的指南重算归一化和专家激活（`--recompute-granularity selective --recompute-modules layernorm moe_act`）：它丢弃这些便宜的输出，并在读取它们的反向之前重新生成（[`random.py#L1042-L1064`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/tensor_parallel/random.py#L1042-L1064)）。带描边的标签属于细粒度激活卸载，该指南卸载注意力的输入与输出以及专家的第一个输入（`--fine-grained-activation-offloading --offload-modules core_attn attn_proj expert_fc1`）。

卸载会在后续模块计算的同时，在另一条 CUDA 流上把这些大模块的输入复制到锁页 CPU 内存（[`fine_grained_activation_offload.py#L1262-L1269`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L1262-L1269)）。每当反向完成一个已卸载的模块，它就在第二条流上开始拷回下一个模块的张量，使这些张量在被需要之前就已位于 GPU 上（[`#L1332-L1342`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L1332-L1342)）。重计算付出的是计算，而卸载付出的是主机与 GPU 之间的带宽，这些复制被计算遮住。下图让三个层分别以保留全部已保存输入、完全重计算、以及上述拆分方式跑完一次前向和一次反向，并追踪每种设置留在 GPU 上的已保存输入。

![How do recomputation and offloading trade memory for time?](pics/figure-56.webp)

图 3.7.7 · [本地交互图](pics/interactive.html#offload-recompute) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=offload-recompute)

在只有三层、一个微批次、时长仅为示意的情况下，完全重计算达到最低的峰值，但多出一次前向；细粒度拆分则保留更多激活，只增加少量小规模重计算，因为它的拷贝在计算期间完成。最后一层把大输入留在 GPU 上，因为它的反向在正向结束后立刻开始，重载会使其停顿（[`fine_grained_activation_offload.py#L630-L637`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L630-L637)）。在模拟中放慢主机链路，拷贝到 CPU 会很晚才完成，峰值随之升高；再放慢一些，反向就要等待重载。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L319-L322"><code>experts.py#L319-L322</code></a> (moe_act needs selective)</summary>

```text
319  self.activation_recompute = (
320      self.config.recompute_granularity == 'selective'
321      and "moe_act" in self.config.recompute_modules
322  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L1130-L1141"><code>experts.py#L1130-L1141</code></a> (activation recomputed, output discarded)</summary>

```text
1130  if self.activation_recompute:
1131      self.activation_checkpoint = tensor_parallel.CheckpointWithoutOutput()
1132      with moe_act_manager as fc1_output:
1133          bias_act_output = self.activation_checkpoint.checkpoint(
1134              bias_act_func, fc1_output, bias_parallel, permuted_probs
1135          )
1136  else:
1137      with moe_act_manager as fc1_output:
1138          bias_act_output = bias_act_func(fc1_output, bias_parallel, permuted_probs)
1139  output, output_bias = apply_module(self.linear_fc2)(bias_act_output, tokens_per_expert)
1140  if self.activation_recompute:
1141      self.activation_checkpoint.discard_output_and_register_recompute(output)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L1262-L1269"><code>fine_grained_activation_offload.py#L1262-L1269</code></a> (offload on the D2H stream after a module's forward)</summary>

```text
1262  def on_group_commit_forward(self, name, forced_released_tensors):
1263      """Called at the end of a layer group's forward pass to trigger offloading."""
1264      if not self.do_offload:
1265          return
1266      debug_rank(f"--on_group_commit_forward {name}")
1267      # Wait for compute to finish before starting offload
1268      self.d2h_stream.wait_stream(torch.cuda.current_stream())
1269      self.bulk_offload(name, forced_released_tensors)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L1332-L1341"><code>fine_grained_activation_offload.py#L1332-L1341</code></a> (reload issued at the start of a group's backward)</summary>

```text
1332  def on_group_start_backward(self):
1333      """
1334      Called at the start of a layer group's backward pass.
1335      Triggers reloading of tensors from CPU.
1336      """
1337      if not self.do_offload:
1338          return
1339      debug_rank(f"--on_group_start_backward {self}")
1340      # Wait for compute to finish before starting reload
1341      self.h2d_stream.wait_stream(torch.cuda.current_stream())
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/pipeline_parallel/fine_grained_activation_offload.py#L630-L639"><code>fine_grained_activation_offload.py#L630-L639</code></a> (the last group of each name stays on the GPU)</summary>

```text
630  # Mark the last group with the same name as not offloadable to make sure
631  # the reloading won't block the main stream.
632  for name, group in last_group_with_same_name.items():
633      if self._offload_margin > 0:
634          group.offload = False
635          self._offload_margin -= 1
636          debug_rank(f"setting offload to false for group {name} at chunk index {chunk_idx}")
637      else:
638          break
639  assert self._offload_margin == 0, "Offload margin is not 0"
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L2601-L2660"><code>transformer_config.py#L2601-L2660</code></a> (offload validation: attn_proj needs core_attn, no offload inside a recomputed <code>moe</code>, not with <code>cpu_offloading</code>)</summary>

```text
2601  if self.fine_grained_activation_offloading:
2602      assert (
2603          not self.cpu_offloading
2604      ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
2605      assert self.offload_modules is not None and len(self.offload_modules) > 0
2606      allowed_modules = {
2607          "core_attn",
2608          "attn_proj",
2609          "expert_fc1",
2610          "fused_group_mlp",
2611          "moe_act",
2612          "attn_norm",
2613          "mlp_norm",
2614          "qkv_linear",
2615          "gdp_qkv",
2616          "shortcut_post_norm",
2617      }
2618      invalid_modules = set(self.offload_modules) - allowed_modules
2619      assert not invalid_modules, (
2620          f'Invalid choices for offload_modules: {invalid_modules}. '
2621          f'Allowed modules are: {allowed_modules}'
2622      )
2623      if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
2624          raise ValueError(
2625              "attn_proj cannot be set to offload_modules alone without core_attn "
2626              "because the input of attn_proj is the output of core_attn, "
2627              "which is needed in core_attn.backward()."
2628          )
2629      if (
2630          "gdp_qkv" in self.offload_modules
2631          and self.recompute_granularity == "selective"
2632          and "gdp_in_proj" in self.recompute_modules
2633      ):
2634          raise ValueError(
2635              "gdp_qkv cannot be set in offload_modules together with gdp_in_proj in "
2636              "recompute_modules, because gdp_in_proj discards the input of the causal "
2637              "conv and rematerializes it at the start of the mixer backward, leaving "
2638              "nothing for the gdp_qkv offload group to keep on the host."
2639          )
2640      if self.recompute_granularity == "selective" and "moe" in self.recompute_modules:
2641          offload_inside_moe = {"moe_act", "expert_fc1", "fused_group_mlp"} & set(
2642              self.offload_modules
2643          )
2644          assert not offload_inside_moe, (
2645              f"Cannot offload {offload_inside_moe} while recomputing the entire MoE layer. "
2646              f"'moe' in recompute_modules wraps the full MoE forward in a checkpoint, "
2647              f"so offloading activations inside it is redundant and will cause errors. "
2648              f"Either remove 'moe' from --recompute-modules or remove "
2649              f"{offload_inside_moe} from --offload-modules."
2650          )
2651      assert (
2652          self.min_offloaded_tensor_size >= 0
2653      ), "min_offloaded_tensor_size must be non-negative."
2654      assert (
2655          self.activation_offload_fraction >= 0 and self.activation_offload_fraction <= 1
2656      ), "activation_offload_fraction must be in range [0, 1]."
2657      assert (
2658          self.delta_offload_bytes_across_pp_ranks >= 0
2659      ), "delta_offload_bytes_across_pp_ranks must be non-negative."
2660
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/experts.py#L860-L876"><code>experts.py#L860-L876</code></a> (paged stash, fused path only)</summary>

```text
860  if self.config.moe_paged_stash:
861      permuted_local_hidden_states = paged_stash_group_start(permuted_local_hidden_states)
862      max_num_tokens = permuted_local_hidden_states.shape[0]
863      # Average/expected tokens is a pre-padding estimate used by paged stashing heuristics.
864      # moe_expert_rank_capacity_factor is required when moe_paged_stash is enabled.
865      cap_factor = self.config.moe_expert_rank_capacity_factor
866      avg_num_tokens = (
867          int(max_num_tokens // cap_factor)
868          if cap_factor is not None and cap_factor > 0
869          else None
870      )
871      stash_context = get_paged_stash_context(
872          name="grouped_mlp",
873          max_num_tokens=max_num_tokens,
874          num_tokens_tensor=tokens_per_expert.sum(),
875          avg_num_tokens=avg_num_tokens,
876      )
```

</details>

</details>

NVIDIA 在加入该特性时测量了这项权衡。在 H100 上，一个采用 DeepSeek-V3 层形状的 14 层模型，卸载其归一化输入和两个专家输入，峰值显存减少 18%，吞吐量损失 2%<sup>[211](#note-mcore-fgo-pr1913)</sup>。

卸载只有在拷贝被隐藏时才能省下显存，而三项设置决定它搬运多少数据。`--activation-offload-fraction` 按正向顺序只卸载合格组中的前一部分，`--min-offloaded-tensor-size` 跳过小张量，默认低于一百万个元素。靠后的流水线阶段同时持有的微批次更少，所需显存也更少，因此 `--delta-offload-bytes-across-pp-ranks` 让每个阶段比前一个阶段卸载得更少。

重计算与卸载减少了每层保留的激活。一层也可能预留远超其激活所需的内存，而一旦用 CUDA graphs 捕获该步，这种情况就会发生：CUDA graphs 无需 CPU 即可重放录制好的内核序列，因此每个缓冲区的大小都必须预先固定。在不丢弃的 MoE 中，一个 rank 收到的 token 数逐步变化，因此每层必须按你允许的最大负载预留专家缓冲区：在使用 `--moe-expert-rank-capacity-factor` 与 HybridEP 或 NCCL EP 后端时，该最大负载即该系数乘以完全均衡的负载。每层都会一直持有这份预留直到其反向执行，然而 [NVIDIA 的 Megatron Core MoE 报告](https://arxiv.org/html/2603.07685v2#S4.SS3.SSS7.Px3)指出，一层为反向实际保留的激活往往小十倍以上<sup>[212](#note-mcore-paged-stash)</sup>。

Megatron 的实验性分页暂存 `--moe-paged-stash` 把一层进行计算的空间与存放数据的空间分开。所有层都在一个预留大小的共享缓冲区中计算，每层正向之后，一条单独的流只把该层的真实 token 拷贝到固定大小的小页中，很像卸载把张量拷贝到 CPU。它需要 `--use-transformer-engine-op-fuser` 以及 FP8 或 NVFP4 专家，而且由于它本身已持有专家激活，Megatron 拒绝将其与卸载 `expert_fc1` 或 `moe_act` 组合使用<sup>[212](#note-mcore-paged-stash)</sup>。

> **Watch**
>
> 在每项改动前后比较峰值显存与单步耗时，因为显存不足的运行会在其最繁忙的 rank 上以内存溢出错误失败，而耗时超过计算的卸载拷贝会表现为更长的反向。因此要观察的峰值显存应取最繁忙 rank 的峰值。Megatron 会打印数据并行 rank 0 的峰值（[`common_utils.py#L407-L427`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/utils/common_utils.py#L407-L427)），并把最后一个 rank 的峰值发送到 [Trackio](https://huggingface.co/docs/trackio)，经由 [2.4](#s-2-4) 中的启动器。要找出最繁忙的 rank，可在每个日志间隔取各 rank 上 `torch.cuda.max_memory_allocated()` 的最大值，或记录各 rank 的 `--record-memory-history` 快照。

> **Recommendation**
>
> 当重叠放不进显存时就采用它：重计算开销小的模块（`--recompute-granularity selective --recompute-modules layernorm moe_act`），并卸载大输入（`--fine-grained-activation-offloading --offload-modules core_attn attn_proj expert_fc1`），而不是重计算每一层，因为那会阻塞重叠。如果单步耗时增长，就调低 `--activation-offload-fraction`。重计算 `layernorm` 或 `moe_act` 无法与 FP8 的延迟缩放方案同时运行（[`transformer_config.py#L2422-L2433`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L2422-L2433)），而在 `ncclep` 后端下，重叠无法与 `expert_fc1` 卸载同时运行（[`#L3606-L3618`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3606-L3618)）。

到目前为止，你都是在不触碰路由器所做选择的前提下围绕它们调优系统。如果让路由器把网络也考虑进来，代价由训练来付，会怎样？

<a id="s-3-7-group-limited-routing"></a>

#### 分组受限路由

一个 token 的 top-k 专家可以位于专家并行组中的任意位置。一旦该组跨越多个节点，一个 token 可能需要在其中许多节点上的专家，其拷贝在分发 token 时和合并输出时都要穿过较慢的节点间网络。朴素的 top-k 路由忽略专家所在的位置，因此没有任何机制把一个 token 的专家限制在少数节点上。

DeepSeek-V3 用分组受限路由补上了缺失的这一约束：它限制 token 在选择之前可以看向何处，“以限制训练期间的通信开销”。其专家分布在 8 个节点上，对每个 token，它对该 token 在各节点上的 top-2 专家分数求和（含 [3.3](#s-3-3) 的均衡偏置），以此给每个节点打分。它保留最好的 4 个节点，再在这些节点上的专家中取 top-k，因此一个 token 最多到达 4 个节点<sup>[42](#note-dsv3-s212)</sup>。下面的图以设备而非节点为单位，把同一条规则与标准 top-k 和 MoGE 并排画出。MoGE（Mixture of Grouped Experts）是华为 Pangu Pro MoE 采用的路由方式，它把专家按设备分成数量相等的组，每台设备一组，并从每组取出相同数量的专家<sup>[213](#note-pangu-pro-moge)</sup>。Intern-S1-Pro 在 8 个 GPU 上做专家并行训练，以同样的方式从 8 个组中各取一个专家<sup>[214](#note-interns1pro-s21)</sup>。

![Expert-parallel routing: fewer devices per token, or even load?](pics/figure-57.webp)

图 3.7.8 · [本地交互图](pics/interactive.html#device-groups) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=device-groups)

逐个设备比较：分组受限路由限制每个 token 能到达多少个设备，而 MoGE 让每个设备的负载均匀，并把每个 token 发往所有设备。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L713-L718"><code>moe_utils.py#L713-L718</code></a> (rank the groups, keep the best ones)</summary>

```text
713  group_scores = (
714      scores.view(num_tokens, num_groups, -1).topk(topk // group_topk, dim=-1)[0].sum(dim=-1)
715  )
716  group_idx = torch.topk(group_scores, k=group_topk, dim=-1, sorted=False)[1]
717  group_mask = torch.zeros_like(group_scores)
718  group_mask.scatter_(1, group_idx, 1)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L721-L728"><code>moe_utils.py#L721-L728</code></a> (top-k inside kept groups)</summary>

```text
721  score_mask = (
722      group_mask.unsqueeze(-1)
723      .expand(num_tokens, num_groups, num_experts // num_groups)
724      .reshape(num_tokens, -1)
725  )
726
727  masked_scores = scores.masked_fill(~score_mask.bool(), float('-inf'))
728  probs, top_indices = torch.topk(masked_scores, k=topk, dim=-1)
```

</details>

</details>

这个上限能省下多少流量取决于调度器。Megatron 的 `alltoall` 调度器为每个专家各发一份 token 副本，而 `flex` 调度器配合 [DeepEP](https://github.com/deepseek-ai/DeepEP)（其内核遵循 DeepSeek-V3 的分组受限路由）为每个节点发一份副本，再在节点内通过 NVLink 转发<sup>[215](#note-dsv3-s322),[216](#note-deepep-readme)</sup>。对于我们的 7B-A1B 模型的一层——64 个专家、top-8、bf16 下宽度为 2,048 的隐藏状态，分布在 2 到 8 个节点上——下图统计了两种调度器下、有该上限与无该上限时跨网络传输的字节数。

![When does group-limited routing cut inter-node traffic?](pics/figure-58.webp)

图 3.7.9 · [本地交互图](pics/interactive.html#group-limited-bytes) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=group-limited-bytes)

使用 `alltoall` 时，上限只是把 token 的副本挪到更少的节点上，因为 token 所在节点之外的每个被选中专家仍各得一份副本；图中的路由器随机给专家打分，不考虑 token 位于哪个节点，因此平均而言跨网络的字节数与无上限时一样多。在 DeepEP 下，token 每到达一个节点就产生一份副本，所以限制节点数就限制了字节数。到达更少的节点也让每个 token 可选的专家更少，这一代价体现在质量而非时间上，不过很小：Xue 等人用该分组限制训练 13B 模型时，其损失只是略高<sup>[217](#note-terrace-t8)</sup>。

近期的 MoE 倾向于取消这一上限。其 V3 曾使用该上限的 DeepSeek 在 DeepSeek-V4 中去掉了它<sup>[27](#note-dsv4-s21)</sup>，GLM、Kimi、Nemotron、MiMo 和 Hy4 也让每个 token 可以到达任意专家。InclusionAI 的 Ling 和 Ring 模型仍以与 DeepSeek-V3 相同的形式保留它：8 个组，每个 token 保留其中 4 个；SK Telecom 的 A.X-K2 保留了它的一个更宽松的版本。

> **Watch**
>
> 当 token 分散到许多节点时，这一步会变慢，因此要观察两个数字。第一个是每个 token 到达的节点数，可用路由追踪以及“哪个 rank 持有哪个专家”的映射离线计算（[A.1](#s-a-1)）。第二个是每个 EP rank 接收的 token 数，由 `--save-tokens-per-expert-interval` 写出的 token 计数求和得到（[A.1](#s-a-1)）。

> **Recommendation**
>
> 先尝试上面的建议，因为它们不改变训练；只有当跨节点的全对全通信仍占这一步的很大一部分时，才转向该上限：上限会改变 token 能选择哪些专家，也就会改变模型学到什么。只有当专家并行跨越多个节点、且调度器对每个节点只发一次 token 时，它才有帮助，正如配合 DeepEP 的 `flex` 调度器那样。此时把 `--moe-router-num-groups` 设为节点数，把 `--moe-router-group-topk` 设为一个 token 最多可到达的节点数，并搭配 `quantile_balancing` 之外的均衡器，因为后者无法与该上限一起运行。否则就不要开启：在单个节点上它不省流量，而使用 `alltoall` 时它平均也不省。

节点上限限制了 token 的副本去往何处，但路由器偏爱的某个专家仍会接收发给它的每一个 token，持有该专家的 rank 最后完成。应该把这个专家的多余 token 拒之门外，还是把该专家复制到更空闲的 rank 上？每种选择各自要付出什么代价？

<a id="s-3-7-capacity-and-replicas"></a>

#### 容量与副本

持有热门专家的 rank 最后完成自己在一步中分到的那部分工作，其他 rank 在下一个同步点等它<sup>[208](#note-mcore-s437)</sup>。默认情况下，Megatron 接受这种等待并保留每一个 token：`--moe-expert-capacity-factor` 未设置时，路由是不丢弃的（[`transformer_config.py#L1009-L1011`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L1009-L1011)），专家接收路由器发给它的任意多个 token。

容量因子给这个数量设了上限。每个专家按其容量保留概率最高的那些 token（[`transformer_config.py#L1024-L1028`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L1024-L1028)），超出容量的 token 会跳过该专家。这能换来一些速度，因为没有专家能以超过其容量的 token 拖慢这一步<sup>[218](#note-pangu-s32)</sup>；它也限制了显存，因为没有专家会为超过其容量的 token 保存激活<sup>[219](#note-stmoe-cf-mem)</sup>。若要得到静态形状，还要加上 `--moe-pad-expert-input-to-capacity`。

容量因子释放出来的显存，也可以换来更好的并行布局。NVIDIA 的 Vavre 等人把 Llama 3-8B upcycling 成含 8 个专家、top-2 路由的 MoE，在 128 块 GPU 上，容量因子为 1 时无需[张量并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=tensor_parallelism)即可运行，每 GPU 达 463 TFLOP/s；而不丢弃训练在张量并行度为 2 时为 392。作者把这一收益归因于更小的显存占用，后者让他们能使用更少的模型并行<sup>[220](#note-vavre-t2)</sup>。

另一种答案保留每一个 token，改为复制热点专家。下图给出处理热点专家的三种方式：不丢弃路由、容量因子，以及按 ECHO 的方式放置的热点专家副本——ECHO 是 Megatron Core 团队报告中的方法，在训练过程中复制热点专家<sup>[208](#note-mcore-s437)</sup>。

![How to handle a hot expert under expert parallelism](pics/figure-59.webp)

图 3.7.10 · [本地交互图](pics/interactive.html#capacity-and-redundancy) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=capacity-and-redundancy)

在一个倾斜的玩具批次上——8 个专家分布在 4 个 rank 上——容量因子会丢弃溢出一个专家的那些选择（主要是热点专家的选择），并按到达顺序丢弃，而 Megatron 的默认做法会保留概率最高的那些。每个被丢弃的选择都会跳过其专家，因此图中画出的那一步变短，模型输出也随之改变。把副本放到最空闲的 rank 上，能让这个玩具中最繁忙的 rank 更接近均值，且不丢弃任何东西。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L1029-L1038"><code>router.py#L1029-L1038</code></a> (drop after top-k)</summary>

```text
1029  # Apply token dropping to probs and routing_map.
1030  if self.config.moe_expert_capacity_factor is not None:
1031      probs, routing_map = apply_router_token_dropping(
1032          probs,
1033          routing_map,
1034          router_topk=self.topk,
1035          capacity_factor=self.config.moe_expert_capacity_factor,
1036          drop_policy=self.config.moe_token_drop_policy,
1037          pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
1038      )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1079-L1112"><code>moe_utils.py#L1079-L1112</code></a> (capacity per expert, keep highest probabilities)</summary>

```text
1079  # Calculate expert capacity
1080  expert_capacity = get_capacity(
1081      num_tokens=num_tokens * router_topk,
1082      num_experts=num_experts,
1083      capacity_factor=capacity_factor,
1084  )
1085
1086  # Create capacity mask based on drop policy
1087  if expert_capacity > num_tokens:
1088      # No need to drop tokens if capacity exceeds the number of tokens
1089      capacity_mask = torch.ones_like(routing_probs).bool()
1090  else:
1091      if drop_policy == "probs":
1092          _, capacity_indices = torch.topk(routing_probs, k=expert_capacity, dim=0, sorted=False)
1093          capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
1094      elif drop_policy == "position":
1095          _, capacity_indices = torch.topk(
1096              routing_map.int(), k=expert_capacity, dim=0, sorted=False
1097          )
1098          capacity_mask = torch.zeros_like(routing_probs).scatter(0, capacity_indices, 1).bool()
1099      else:
1100          raise ValueError(f"Invalid drop_policy: {drop_policy}")
1101
1102  # Apply capacity constraints
1103  if pad_to_capacity:
1104      final_map = capacity_mask
1105      final_probs = routing_probs * final_map
1106  else:
1107      # Get exceed mask and maskout exceeded probs and indices
1108      final_map = torch.logical_and(routing_map, capacity_mask)
1109      final_probs = routing_probs * final_map
1110
1111  return final_probs, final_map
1112
```

</details>

</details>

真实训练中的丢弃比例低于这个玩具：容量因子取 1.5 时，华为盘古团队在 20B MoE 上观察到约 6% 的 token 被丢弃，在其 718B 上约 8%<sup>[218](#note-pangu-s32)</sup>。副本可以把各 rank 均衡到几乎精确。Wei 等人的 UltraEP 为每个 micro-batch 和每一层重新规划副本，把三次训练——DeepSeek-V3、Qwen3-235B 和 GLM-4.5-Air——中最繁忙 rank 的负载，从原生 Megatron-LM 下平均负载的 1.30 至 2.86 倍，降到 1.01 至 1.03 倍<sup>[221](#note-ultraep-f11)</sup>。

副本在训练中的代价高于推理服务。每个副本都需要在前向传播中把该专家的权重发送到其所在的 rank，并在反向传播中把其梯度规约回原始副本，因此 ECHO 的规划器尽量少建副本：它统计每个专家超出每 rank 平均负载的 token 数，找出较空闲 rank 上的空余空间，把前者塞进后者，然后在计算完成后丢弃这些副本。均衡的 rank 会带来两重回报：等待更少，缓冲区更小——因为 CUDA graphs 会按最坏情况确定其静态缓冲区的大小，而 [3.7 显存](#s-3-7-memory)中的分页暂存正是为绕开同样这些最坏情况缓冲区而设计的<sup>[222](#note-mcore-echo)</sup>。

推理服务存在同样的问题，只是没有梯度，因此其副本存续的时间远长于 ECHO 的副本——后者在每次前向传播中都会重新规划。DeepSeek-V3 依据其在线服务的负载重新选择冗余专家，间隔约 10 分钟<sup>[223](#note-dsv3-redundant)</sup>。DeepInfer 是 DeepSeek 用来服务 V4.1-Flash 的引擎，它给每块 GPU 预留空闲槽位以存放最繁忙专家的副本，在最近一个窗口内统计每个专家的负载，并在 prefill 中每 1,000 步、在 decode 中每 10,000 步重新放置副本，据此最慢的 GPU 保持在均值的 1.09 倍以内，如 3.3 节所述<sup>[71](#note-deepinfer-eplb)</sup>。

丢弃会损害质量吗？已发表的对比结果表明，它确实要付出一定的损失代价。华为盘古团队分别用容量因子 1.5 和不丢弃训练了一个 20B MoE，不丢弃的那次运行全程保持更低的损失，且差距随专家数量增大<sup>[218](#note-pangu-s32)</sup>。Gale 等人在构建 MegaBlocks 时发现了同样的现象：没有 token 被丢弃时损失最低<sup>[224](#note-megablocks-f2)</sup>。

下游基准测试可能掩盖这一差距：Vavre 等人 upcycling 得到的 Llama 3 MoE，在他们尝试的每个容量因子下以及在不丢弃路由下，MMLU 得分相差都不到 1 分<sup>[225](#note-vavre-t4)</sup>。被丢弃的 token 落在哪里也很重要。Meta 的 MobileMoE 用容量因子做预训练，并在微调时切换到不丢弃路由，因为在微调中丢弃会把 token 从指令—回复对中剔除<sup>[226](#note-mobilemoe-sft)</sup>。

用容量上限训练的模型，在推理服务时不必沿用该上限。Zoph 等人用高于训练时的容量因子评估其 ST-MoE 模型时，对比中的每个模型得分都更好<sup>[227](#note-stmoe-t8)</sup>。DeepSeek-V2 就是为这种切换而设计的：训练时它在每台设备上丢弃 token，但约 10% 的训练序列从不丢弃，因此推理时它可以自行选择是否丢弃 token，同时仍与训练方式保持一致<sup>[228](#note-dsv2-s224)</sup>。

> **Watch**
>
> 启用容量因子后，token 会被静默丢弃，因此要把丢弃频率与验证损失放在一起观察。`--moe-routing-trace-path` 写出的路由追踪会跳过每一条有 token 被丢弃的记录（[`router_trace.py#L353-L360`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py#L353-L360)）。要统计丢弃量，可用路由器上的 forward hook 计算每一层中被丢弃的 token-专家分配占比：`1 - kept / (tokens * topk)`，其中 `kept` 是路由图中保留下来的分配数。

> **Recommendation**
>
> 默认保持不丢弃。当一个热点专家拖慢这一步、而负载较轻的 rank 尚有余量显存时，复制该专家即可在不触碰损失的情况下平衡各 rank，尽管 ECHO 的专家复制仍是一个尚未合并的 pull request<sup>[208](#note-mcore-s437)</sup>。当显存紧张且可以接受略高的损失时，使用容量因子；静态形状还需要 `--moe-pad-expert-input-to-capacity`。微调时回到不丢弃，因为被丢弃的 token 会落在指令-响应对内部。

无论丢弃 token 还是全部保留，专家保留的每个 token 都要穿过它的 GEMM，而到目前为止这些 GEMM 一直跑在 bf16 下。像 FP8 这样更低的精度能否让这部分计算更便宜、让它保存的激活更小，同时不损害损失？

<a id="s-3-7-precision"></a>

#### 精度

MoE 层的大部分计算位于其矩阵乘法之中，而其激活显存的大部分位于这些乘法为反向传播保存的输入之中。相对 bf16，FP8 将两者的字节数都减半，且其 Tensor Core 运算在 Hopper 和 Blackwell GPU 上运行得更快<sup>[229](#note-mcore-fp8-why)</sup>。这些收益有多少能落到这一步上，取决于乘法占这一步的比例，以及量化这些张量的代价；对于大规模 MoE 训练，Megatron Core 团队报告端到端约为 10% 到 25%<sup>[229](#note-mcore-fp8-e2e)</sup>。

并非每个算子都能采用更低的精度。下图展示了一层之内前向与反向时 FP8 运行的位置，遵循 DeepSeek-V3 训练时的划分：每个线性层的前向乘法及其两个反向乘法都以 FP8 运行，而 embedding、输出头、归一化、注意力核心和路由器保持 BF16 或 FP32<sup>[230](#note-dsv3-fp8)</sup>。

![Where FP8 runs in an MoE layer](pics/figure-60.webp)

图 3.7.11 · [本地交互图](pics/interactive.html#fp8-layer) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=fp8-layer)

显存节省来自反向传播。权重梯度乘法要读取前向传播保存的输入，因此将该输入保持为 FP8 可使其减半，就 DeepSeek-V3 而言约为每 GPU 16 GB 激活<sup>[231](#note-mcore-fp8-mem)</sup>。主权重、权重梯度和优化器状态保持更高精度<sup>[230](#note-dsv3-fp8)</sup>。

路由器是需要保护的部分。它的分数决定每个 token 的专家选择，因此那里的量化噪声可能改变选择并破坏训练稳定性，这也是 Megatron Core 报告将其保持在 FP32 的原因<sup>[232](#note-mcore-s51)</sup>。在 Megatron 中，路由器不是 [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) 层，因此 FP8 永远不会作用到它，`--moe-router-dtype fp32` 设定其数学运算的精度（[`router.py#L125-L130`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L125-L130)，[3.1 精度](#s-3-1-precision)）。量化后的分组 GEMM 需要将每个专家的 token 数填充到对齐的大小，这由 `--moe-router-padding-for-quantization` 提供（[`transformer_config.py#L851-L854`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L851-L854)）。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/fp8_utils.py#L779-L829"><code>fp8_utils.py#L779-L829</code></a> (format and recipe to TE)</summary>

```text
779  if config.fp8 == "e4m3":
780      fp8_format = transformer_engine.common.recipe.Format.E4M3
781  elif config.fp8 == "hybrid":
782      fp8_format = transformer_engine.common.recipe.Format.HYBRID
783  else:
784      raise ValueError("E4M3 and HYBRID are the only supported FP8 formats.")
785
786  # Select fp8 recipe (TE version >= 2.1.0).
787  fp8_recipe = None
788  if is_te_min_version("2.1.0"):
789      if config.fp8_recipe == Fp8Recipe.delayed:
790          fp8_recipe = TEDelayedScaling(
791              config=config,
792              fp8_format=fp8_format,
793              override_linear_precision=(False, False, not config.fp8_wgrad),
794          )
795      elif config.fp8_recipe == Fp8Recipe.tensorwise and is_te_min_version("2.2.0.dev0"):
796          fp8_recipe = transformer_engine.common.recipe.Float8CurrentScaling(
797              fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
798          )
799      elif config.fp8_recipe == Fp8Recipe.blockwise and is_te_min_version("2.3.0.dev0"):
800          fp8_recipe = transformer_engine.common.recipe.Float8BlockScaling(
801              fp8_format=fp8_format
802          )
803      elif config.fp8_recipe == Fp8Recipe.mxfp8:
804          fp8_recipe = transformer_engine.common.recipe.MXFP8BlockScaling(
805              fp8_format=fp8_format, fp8_dpa=config.fp8_dot_product_attention
806          )
807      elif config.fp8_recipe == Fp8Recipe.custom:
808          assert config.fp8_quantizer_factory is not None
809          fp8_recipe = _get_custom_recipe(config.fp8_quantizer_factory)
810      else:
811          raise ValueError(
812              "Float8CurrentScaling, MXFP8BlockScaling, Float8BlockwiseScaling and "
813              "DelayedScaling are the only supported FP8 recipes. Please also make sure "
814              "you are using a compatible TE version."
815          )
816  else:
817      # Assert that the user is using delayed scaling.
818      assert config.fp8_recipe == Fp8Recipe.delayed, (
819          "Please make sure to use TransformerEngine version >= 2.2.0.dev0 for "
820          "Float8CurrentScaling, >= 2.1.0 for MXFP8BlockScaling, and >= 2.3.0.dev0 for "
821          "Float8BlockScaling."
822      )
823      fp8_recipe = TEDelayedScaling(
824          config=config,
825          fp8_format=fp8_format,
826          override_linear_precision=(False, False, not config.fp8_wgrad),
827      )
828  return fp8_recipe
829
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/token_dispatcher.py#L652-L657"><code>token_dispatcher.py#L652-L657</code></a> (pad routing for quantization)</summary>

```text
652  if self.config.moe_router_padding_for_quantization:
653      pad_multiple = get_align_size_for_quantization(self.config)
654      if is_experimental_enabled() and self.config.moe_permute_fusion:
655          self.routing_map = fused_pad_routing_map(self.routing_map, pad_multiple)
656      else:
657          self.routing_map = pad_routing_map(self.routing_map, pad_multiple)
```

</details>

</details>

该方案决定缩放因子跟随数据的精细程度。若每个张量只有一个缩放因子，最大的离群值就为其余所有值设定了范围，因此 DeepSeek-V3 和 Ling 2.0 按 1×128 元素的 tile 缩放激活与梯度，按 128×128 的块缩放权重<sup>[233](#note-dsv3-fp8-tiles),[234](#note-ling-fp8)</sup>。Megatron Core 报告建议在 Hopper 上采用这种分块方案，在 Blackwell 上采用 MXFP8，即每 32 个元素一个缩放因子<sup>[235](#note-mcore-fp8-recipes)</sup>。通过 `--fp8-format` 和 `--fp8-recipe` 选择它们，分块方案需要 Transformer Engine 2.3 或更新版本（[`fp8_utils.py#L799`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/fp8_utils.py#L799)）。

FP8 也可以跨越网络。DeepSeek-V3 在分发前将 token 量化为 FP8，因为专家的第一层本来就以 FP8 读取它们；“类似的策略也应用于 MoE 下投影之前的激活梯度”，而“前向与反向的 combine 组件”都保持 BF16<sup>[236](#note-dsv3-fp8-comm)</sup>。在 Megatron 中，`--moe-dispatch-fwd-dtype mxfp8` 和 `--moe-combine-bwd-dtype mxfp8` 让分发的载荷和经 combine 回传的梯度以 MXFP8 传输。两者都需要 flex dispatcher 的 `ncclep` 后端（[`transformer_config.py#L2150-L2158`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L2150-L2158)），而 MXFP8 本身需要 Blackwell 级 GPU（[`#L656-L661`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L656-L661)）。

长时间训练报告损失保持稳定。DeepSeek 用 FP8 训练了 16B 和 230B 的 MoE，各约一万亿 token，两者相对各自 BF16 基线的误差都保持在 0.25% 以内<sup>[237](#note-dsv3-fp8-val)</sup>。Ling-1T 在 900B token 上保持在相同界限内，平均约 0.1%，同时 FP8 将其 MFU 提升约 15%<sup>[234](#note-ling-fp8)</sup>。

4 bit 是再往下的下一步，首批大型 MoE 已在该精度上完成预训练。NVIDIA 在 25T token 上以 NVFP4<sup>[旁注11](#aside-11)</sup>训练了 Nemotron 3 Super（120B 参数、12B 激活），大多数线性层的三个乘法都以其运行。例外之处说明了 4 bit 何时不够用：网络最后 15%、注意力投影、embedding 与多 token 预测层保持 BF16，Mamba 输出投影因在 NVFP4 下发生下溢而以 MXFP8 运行。该方案还以二维块缩放权重，使前向与反向看到相同的量化权重，对权重梯度乘法的输入施加随机 Hadamard 变换，并对梯度做随机舍入<sup>[238](#note-nemotron3s-nvfp4)</sup>。Nemotron 3 Ultra（550B 参数、55B 激活）以相同方案在 20T token 上跟进，当 NVIDIA 从其检查点分支出 BF16 训练时，与它们的损失差距平均保持在 0.4% 以内<sup>[239](#note-nemotron3u-nvfp4)</sup>。

<a id="aside-11"></a>

> **旁注 11**　一种 4 位浮点格式，每 16 个元素组成的块使用一个 FP8 缩放因子，另有一个按张量的 FP32 缩放因子。

FP4 将保存的输入压缩到 BF16 大小的四分之一，而 FP8 只压缩到一半<sup>[231](#note-mcore-fp4-mem)</sup>，而原生 FP4 乘法需要 Blackwell 级 GPU<sup>[240](#note-nvfp4-hw)</sup>。Hopper 没有 4 位 Tensor Core 指令，但浙江实验室的 Zhang 等人用软件模拟的 MXFP4 存储了一个 671B MoE 的激活值与前向分发流量，同时其乘法仍保持在 FP8，把峰值激活显存削减了 14.8%，并匹配了强 FP8 基线的收敛。释放出的显存让这次运行减少了重计算，其运行速度比能够放得下的最佳 FP8 配置快 12.5%<sup>[241](#note-fp4-hopper)</sup>。

> **Watch**
>
> 一次 FP8 运行的损失应在整个训练过程中与 BF16 保持接近，因此可将其与相同配置的 BF16 运行比较，看相对差异。DeepSeek 的 16B 与 230B 运行以及 Ling-1T 都保持在 0.25% 以内，因此明显超出该值、或持续扩大的差距，都指向训练配方。在 NVFP4 下，还应统计专家层中恰好为零的权重梯度元素。在 Nemotron 3 Super 中，随着部分专家里低范数通道收缩至零，这类元素在预训练结束时增长到全部参数的 7%；在 Nemotron 3 Nano 上的一次较小规模消融中，切回 BF16 使该计数回到基线<sup>[242](#note-nemotron3s-zeros)</sup>。

> **Recommendation**
>
> 当线性层占据单步的大部分时间时使用 FP8：Hopper 上采用分块配方，Blackwell 上采用 MXFP8，并让路由器、归一化与注意力核心保持更高精度。在大型 MoE 上，预期吞吐量提升约 10% 到 25%，损失与 BF16 的差距在零点几个百分点以内。在 Blackwell 上，NVFP4 是再下一档，Nemotron 3 的配方会把最后几层、注意力投影与嵌入保持在 BF16。

<a id="section-7"></a>

#### 观察要点

| 环节 | 症状 | 观察信号 |
| --- | --- | --- |
| 性能分析 | `slow`：单步耗时超出应有水平。 | 先看单步时间或 TFLOP/s。然后从追踪中看全对全通信在单步中暴露了多少。 |
| 互连 | 跨多个节点 `slow`：当 NCCL 回退到 TCP socket 时，我们的 EP16 代理慢了约 25 倍，1.7 对 42.0 TFLOP/s。 | 在 `NCCL_DEBUG=INFO` 下检查 “Using network” 是否为预期的传输方式：InfiniBand 显示 IB，EFA 上的 OFI 插件显示 Libfabric；Socket 表示发生了回退。然后比较节点内与跨节点的 nccl-tests alltoall 总线带宽（[2.1](#s-2-1)），以及节点内 EP 与跨节点 EP 下的 TFLOP/s。 |
| 重叠 | `slow`：全对全通信未被计算掩盖。 | 比较改动前后每 GPU 的 TFLOP/s（`--log-throughput`）。暴露出的全对全通信占比只用于解释变化。 |
| 显存 | `OOM`：某个 rank 显存不足。`slow`：重计算，或耗时超过计算的卸载重载，增加了单步时间。 | 每次改动后比较单步时间与峰值显存。使用最繁忙 rank 的峰值：跨 rank 的最大 `torch.cuda.max_memory_allocated()`，或每 rank 的 `--record-memory-history` 快照。更长的反向传播可能暴露耗时超过计算的卸载重载。 |
| 分组受限路由 | `slow`：每个 token 都扇出到多个节点。 | 每个 token 到达多少节点（路由追踪与专家到 rank 的映射），以及每个 EP rank 收到多少 token（token 计数），[A.1](#s-a-1)。 |
| 容量与副本 | `learns badly`：token 被静默丢弃。`OOM`：某个 rank 显存不足。 | 每层被丢弃的 token-专家分配占比，`1 - kept / (tokens * topk)`，取自路由器前向 hook，并与验证损失并列观察。路由追踪会跳过有丢弃的记录。 |
| 精度 | `slow`：相对 bf16 没有加速。`learns badly`：损失高于 bf16。 | 整个训练过程中相对相同配置 BF16 运行的损失差异；DeepSeek 的 16B 与 230B 运行以及 Ling-1T 保持在 0.25% 以下<sup>[237](#note-dsv3-fp8-val),[234](#note-ling-fp8)</sup>。在 NVFP4 下，还要统计恰好为零的专家权重梯度元素：在 Nemotron 3 Super 中这些元素达到全部参数的 7%<sup>[242](#note-nemotron3s-zeros)</sup>。 |

现在你已经掌握了 MoE 层的每个组成部分，从挑选专家的路由器，到专家计算所用的精度。训练结束后，当模型进入推理服务时，这些选择中还有哪些仍然重要？

<a id="s-4"></a>

## 4. 从训练到推理服务

模型只训练一次，但只要仍有人使用，它就要一直提供服务。到目前为止，本手册讲的是第一部分：让 MoE 训练得又快又好。本章讲第二部分。

推理服务用另一套数字来评判模型。一次训练运行以单步耗时和损失衡量；一个推理服务系统则以每个请求多快拿到答案、以及回答所有这些请求需要多少块 GPU 来衡量。两者面对的是同一个模型，但目标不同，因此某些在训练时正确的选择，在训练结束后值得再看一眼。

MoE 需要重新审视的地方比稠密模型更多。每个 token 只经过少数几个专家，但每个专家通常都要常驻显存，以防某个 token 选中它，因此模型在每 token 计算量上便宜、在显存上昂贵。一旦请求开始逐 token 解码，每个专家在每一步也只看到少数几个 token，这使得专家分散到多少块 GPU 上本身成为一个推理服务决策。注意力与专家——在目前采用的布局中它们共享每一块 GPU——对硬件的需求也不相同。

本章逐项讨论这些差异。先从 k 开始，即路由器为一个 token 选出的专家集合的大小。接着看专家占用多少显存、应分散到多少块 GPU 上，以及注意力与专家分别应在何处运行。最后讨论 RL 后训练——在那里，推理引擎写出训练器用于学习的样本，而两者可能对每个 token 经过了哪些专家给出不一致的结论。

这些改动中的第一个，是你在推理服务时设定的一个数字。如果你用与训练时不同数量的专家来服务每个 token，它的输出会怎样？

<a id="s-4-serving-a-different-k"></a>

### 用不同的 k 提供服务

训练固定了每个 token 使用多少专家，但没有任何东西阻止你在推理时用更少的专家。从某个 token 的 top k 中去掉的每个路由专家都节省了计算，而每个专家仍为确实选中它的 token 常驻，因此显存占用不变<sup>[243](#note-kcut-cost)</sup>。难点在于路由权重。做重归一化（[3.1](#s-3-1)）的路由器把被选中专家的概率除以它们的和，因此专家分支输出的尺度，即其增益，是按训练时的 k 设定的。当你用更少的专家提供服务时，幸存者之间共享同一个总量，每个专家得到的权重都比训练 k 下更大。因此更小的 k 同时改变了两件事：哪些专家运行，以及每个专家贡献多少。

Chen 和 Yao 用一个整数把这两种效应分开。他们保留 top k1 个专家，但将其权重除以 top k2 的 softmax 质量，k2 在推理服务时选定，无需训练。令 k2 = k1 就是对幸存者的常规重归一化，为每层选择不同 k 的 LExI 也采用这一做法<sup>[244](#note-lexi-gate)</sup>；令其等于专家总数则取消重归一化；令其等于训练时的 k，则把增益锚定到模型训练时的取值上。

下图让一个模拟 token 穿过一个形状仿照 Qwen3.6-35B-A3B 路由器的 softmax，即 256 个路由专家、以 top-8 训练，并以更小的 k 为其提供服务，每个分母对应一行。观察中间面板随 k 下降的变化：除以幸存者之和时，每个被服务的专家权重都比 top-8 时更大；除以训练时的 top 8 质量时，它保持训练时的权重；除以 top 16 质量时，它的权重更小。右侧面板给出每一行测得的 MMLU 变化。

![Serving a smaller top-k: which sum should renormalize the routing weights?](pics/figure-61.webp)

图 4.1 · [本地交互图](pics/interactive.html#serving-smaller-k) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=serving-smaller-k)

该路由器比较平坦，其 top 8 个专家在 WikiText 上平均只占 0.182 的 softmax 质量<sup>[245](#note-kcut-t3)</sup>，因此分母会让增益移动很远。相对于以训练 top-8 取得的 81.65% MMLU，top-4 在四个幸存者上重归一化后低 4.65 分，除以 top-8 质量则低 3.10 分。除以 top-16 质量时，它低 0.35 分，这一降幅并不显著（p = 0.66）。完全不做重归一化时，top-6 损失 27.45 分<sup>[246](#note-kcut-t5)</sup>。作为回报，top-4 使每 token 的激活路由参数减半，从 1.006B 降到 0.503B，节省了每个 token 所用全部参数的 17%<sup>[243](#note-kcut-cost)</sup>。

分母有多重要取决于路由器有多平坦。在 Gemma-4-26B-A4B 上，其 128 个专家中的 top 8 占 0.302 的质量，在 top-6 时去掉重归一化使困惑度上升 0.7%，而在 Qwen 模型上是 356%。两个结果都来自 softmax 路由器<sup>[247](#note-kcut-appa)</sup>。

用比训练时更多的专家提供服务会增加每 token 的计算量，而质量未必随之提升。在 Gu 等人于 OLMoE-1B-7B（以 top-8 训练）上的微调实验中，以 top-16 提供服务使九项 benchmark 的平均分从 41.35 变为 41.09，落在他们报告的误差棒之内。多出来的专家构成模型从未一起训练过的组合，因此在他们的实验中，当 k 只在推理服务时改变，更大的 k 并没有帮助<sup>[248](#note-emoe-s32)</sup>。

[Megatron](https://github.com/NVIDIA/Megatron-LM) 完全按照 `--moe-router-topk` 的取值提供服务，权重也跟随你训练出的路由器。默认情况下，softmax 路由器只在 top-k 个 logits 上做 softmax，因此较小的 k 会在幸存者上重新归一化，即 Chen 和 Yao 的 k2 = k1。使用 `--moe-router-pre-softmax` 时，权重来自完整的 softmax，永不重新归一化。sigmoid 路由器在 k 大于 1 时除以其 top-k 之和；任何路由器只要设置了 `--moe-router-topk-scaling-factor`，就会乘以该系数。在 transformers 的 Qwen3-MoE 中，服务时的 k 是 `num_experts_per_tok`，且仅当设置了 `norm_topk_prob` 时，路由权重才除以其 top-k 之和。任何其他分母都需要在两种路由器之一里打几行补丁：保留 top-k1 个专家，并除以 top-k2 的质量。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L913-L947"><code>moe_utils.py#L913-L947</code></a> (top-k weights: softmax before or after top-k, sigmoid divided by its top-k sum, then scaled)</summary>

```text
913  if score_function == "softmax":
914      if use_pre_softmax:
915          scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
916          if precomputed_indices is not None:
917              top_indices = precomputed_indices
918              probs = torch.gather(scores, dim=1, index=top_indices)
919          else:
920              probs, top_indices = compute_topk(scores, topk, num_groups, group_topk)
921      else:
922          if precomputed_indices is not None:
923              top_indices = precomputed_indices
924              scores = torch.gather(logits, dim=1, index=top_indices)
925          else:
926              scores, top_indices = compute_topk(logits, topk, num_groups, group_topk)
927          probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
928  elif score_function in ("sigmoid", "sqrtsoftplus"):
929      if score_function == "sigmoid":
930          scores = torch.sigmoid(logits.float())
931      else:
932          scores = torch.nn.functional.softplus(logits.float()).sqrt()
933      if precomputed_indices is not None:
934          top_indices = precomputed_indices
935          scores = torch.gather(scores, dim=1, index=top_indices)
936      elif expert_bias is not None:
937          scores_for_routing = scores + expert_bias.float()
938          _, top_indices = compute_topk(scores_for_routing, topk, num_groups, group_topk)
939          scores = torch.gather(scores, dim=1, index=top_indices)
940      else:
941          scores, top_indices = compute_topk(scores, topk, num_groups, group_topk)
942      probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores
943  else:
944      raise ValueError(f"Invalid score_function: {score_function}")
945
946  if scaling_factor:
947      probs = probs * scaling_factor
```

</details>

建议：打一个几行的补丁，保留前 k1 个专家并除以 top-k2 的质量，改动落在那里或 transformers 的路由器中；然后做下面的 served-k 扫描。

</details>

> **Watch**
>
> 在带标注的任务上以及困惑度上分别评估每个服务时的 k，因为两者可能并不一致：在 35B 模型上用 top-6 时，以训练时的 top-8 质量作分母困惑度最低，而 MMLU 在以 top-16 质量作分母时最高<sup>[249](#note-kcut-ppl)</sup>。

> **Recommendation**
>
> 当你需要降低每个 token 的路由专家计算量、又能把所有专家留在显存中时使用：服务更小的 k，并用比幸存者自身质量更大的质量去除它们的权重。在 Qwen3.6-35B-A3B 上用 top-4 时，除以 top-16 质量使 MMLU 与训练模型的差距保持在 0.35 分以内<sup>[246](#note-kcut-t5)</sup>。请在自己的模型上检查分母，因为它的影响程度取决于你的路由器有多平坦<sup>[247](#note-kcut-appa)</sup>。

降低 k 节省了计算，但每个专家仍留在显存中。当限制服务的是显存而非计算时，如何让专家占用更少的显存？

<a id="s-4-low-bit-experts"></a>

### 低位宽专家

训练结束后权重不再变化，两个数字描述了它们在服务时的开销：在显存中占用的字节，以及每个解码 token 读取的字节。在 MoE 中，路由专家占据大部分参数，因此它们的精度决定了模型的大部分体积；只把它们以 4 bit 存储、其余部分保持更宽的格式，就能拿到大部分节省。

一些前沿 MoE 已经以这种方式发布。OpenAI 在 gpt-oss 的后训练中把 MoE 权重量化为 MXFP4，合每参数 4.25 bit。这些权重占参数总量的 90% 以上，因此 120b 模型可以放进单张 80 GB GPU<sup>[250](#note-gptoss-mxfp4)</sup>。Moonshot 在 SFT 和 RL 中把 Kimi K3 的路由专家量化为 MXFP4，其余部分保持更高精度<sup>[21](#note-k3-qat)</sup>。DeepSeek-V4 在后训练中用 MXFP4 量化感知训练<sup>[旁注12](#aside-12)</sup>训练其 MoE 专家权重<sup>[251](#note-dsv4-fp4qat)</sup>，GLM 团队则在 GLM-5 的 SFT 阶段应用 INT4 量化感知训练<sup>[252](#note-glm5-int4)</sup>。这四者中量化都发生在预训练之后，因此你的预训练配置无需改动。

<a id="aside-12"></a>

> **旁注 12**　在前向传播中把权重量化到目标格式来进行训练。

下图比较了存储 gpt-oss-20b 的三种方式，每次只解码一个 token：全部用 bf16、只有路由专家用 4 bit、以及每个线性层都用 4 bit。每根柱子是模型在显存中的大小，其中的蓝色块是一个 token 读取的权重。从第一行到第二行，比较模型缩小的幅度与一个 token 读取量缩小的幅度，再看第三行里把注意力放到 4 bit 又额外带来了什么。

![Which weights to store in 4 bits: routed experts or every linear layer?](pics/figure-62.webp)

图 4.2 · [本地交互图](pics/interactive.html#low-bit-experts) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=low-bit-experts)

把专家存成 4 bit 使 gpt-oss-20b 从 39.0 GiB 缩小到 12.8 GiB，体积变为三分之一，但每个解码 token 读取的权重字节只从 6.72 GiB 降到 3.45 GiB，约一半。在 batch-1 解码中，一个 token 每层只读取 32 个专家中的 4 个，却要读取全部注意力与 unembedding，因此一旦专家变小，这些 bf16 权重就占了它读取权重的三分之二。把注意力也放到 4 bit 还能再削减四分之一的读取量，却只释放 0.9 GiB 显存，因为注意力占的参数很少。

已发布的检查点两种范围都有。ZAYA1-8B 的 MXFP4 版本只量化路由专家，Kimi K2 Thinking 和 Qwen 为 Qwen3.5 提供的 GPTQ-Int4 版本也是如此，只是用 int4 而非 MXFP4<sup>[253](#note-lowbit-experts-cfg)</sup>。Qwen 为 Qwen3 的 30B MoE 提供的 GPTQ-Int4 版本，以及腾讯为 Hunyuan-A13B 提供的版本，也把注意力放进 int4，只留下路由器、嵌入与输出头未量化<sup>[254](#note-lowbit-all-cfg)</sup>。

Megatron 通过 ModelOpt 导出：`examples/post_training/modelopt/quantize.py` 在 `--export-quant-cfg` 中接受 ModelOpt 配置名，FP8 导出用 `FP8_DEFAULT_CFG`，其选项包括 `--weight-only` 和 `--sync-expert-weight-amax`。要以 4 bit 训练，设置 `--fp4-format e2m1`，即在 Blackwell 上通过 [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) 使用 NVFP4，这需要 Transformer Engine 2.7 或更新版本，且不能与 `--fp8-format` 组合使用。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/post_training/arguments.py#L56-L61"><code>post_training/arguments.py#L56-L61</code></a> (<code>--export-quant-cfg</code>)</summary>

```text
56  group.add_argument(
57      "--export-quant-cfg",
58      type=str,
59      default=None,
60      # TODO replace choices with mtq.config.choices after deprecating the shorter aliases
61      help="Specify a quantization config from mtq.config.choices.",
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/examples/post_training/modelopt/quantize.py#L159-L176"><code>quantize.py#L159-L176</code></a> (export options: <code>--weight-only</code>, <code>--sync-expert-weight-amax</code>)</summary>

```text
159  group.add_argument("--weight-only", action="store_true", help="Disable input quantization.")
160  group.add_argument(
161      "--recipe",
162      type=str,
163      default=None,
164      help=(
165          "PTQ recipe YAML file or name without suffix (e.g. "
166          "'general/ptq/nvfp4_default-fp8_kv', "
167          "'models/Nemotron-3-Super-120B-A12B/super-nvfp4'). "
168          "When set, --export-quant-cfg / --export-kv-cache-quant are ignored; "
169          "the recipe is authoritative for quant_cfg, algorithm, and KV cache config."
170      ),
171  )
172  group.add_argument(
173      "--sync-expert-weight-amax",
174      action="store_true",
175      help="Synchronize expert weight amax across experts.",
176  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L735-L743"><code>transformer_config.py#L735-L743</code></a> (<code>--fp4-format</code>, NVFP4 through Transformer Engine)</summary>

```text
735  fp4: Optional[Literal['e2m1']] = field(
736      default=None, metadata={"argparse_meta": {"arg_names": ["--fp4-format"]}}
737  )
738  """If set, enables the use of FP4 precision through Transformer Engine. Currently only
739  supports 'nvfp4' which uses NVFP4BlockScaling recipe (requires TE >= 2.7.0.dev0)."""
740
741  fp4_recipe: Optional[Literal['nvfp4', 'custom']] = "nvfp4"
742  """If set, enables the use of FP4 precision through Transformer Engine. Currently only
743  'nvfp4' is supported which uses NVFP4BlockScaling recipe for Blackwell+ architecture."""
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/arguments.py#L1060-L1070"><code>arguments.py#L1060-L1070</code></a> (FP4 needs Transformer Engine 2.7, not with <code>--fp8-format</code>)</summary>

```text
1060  # FP4 and FP8 are mutually exclusive
1061  if args.fp4 and args.fp8:
1062      raise ValueError("--fp4-format and --fp8-format cannot be used simultaneously. Please choose one.")
1063
1064  # FP4 param requires FP4 mode
1065  if args.fp4_param_gather and not args.fp4:
1066      raise ValueError("--fp4-param-gather must be used together with --fp4-format.")
1067
1068  # FP4 requires TE >= 2.7.0.dev0
1069  if args.fp4 and not is_te_min_version("2.7.0.dev0"):
1070      raise ValueError("--fp4-format requires Transformer Engine >= 2.7.0.dev0 for NVFP4BlockScaling support.")
```

</details>

建议：我们的 t56 链路，简化为：在 EP1 下单 GPU 做 PTQ 导出，24 轮 QAT，然后运行逐专家失真脚本。

</details>

> **Watch**
>
> 把每个专家的量化误差对其 token 数作图，token 数使用 [3.0](#s-3-0) 中的逐专家计数，这样因很少被路由而受损的专家就会凸显出来。然后在相同文本上比较量化导出与 Megatron 的损失。

> **Recommendation**
>
> 当服务受限于显存，或受限于每个 token 读取的字节数时使用：在后训练中把路由专家量化为 4 bit，其余部分保持更高精度，如同 Kimi K3 那样。

用更少的比特存放专家，能缩小每块 GPU 所容纳的内容，但把专家铺到多少块 GPU 上仍未确定。一旦请求逐个 token 到达，你是否应当像训练时那样，把它们铺到同样多的 GPU 上？

<a id="s-4-expert-parallelism-at-serving"></a>

### 推理服务中的专家并行

训练为一种步骤选定专家并行大小：一批一起处理的大量 token。推理服务则运行两种步骤。预填充步骤处理 prompt，DeepSeek 的引擎允许这样一个步骤每 GPU 承载最多 32,768 个 token<sup>[255](#note-deepinfer-qa-chunk)</sup>。解码步骤只承载每个在途请求的下一个或下几个 token，因此每个专家在每一步看到的 token 很少。把专家放到更多 GPU 上对此有帮助：每块 GPU 持有的专家更少，每一步读取的权重也更少，而全对全通信为每个专家聚起更大的批次<sup>[256](#note-deepinfer-qa-par)</sup>。

DeepSeek 在服务 DeepSeek-V4.1-Flash 时，对两个阶段做了方向相反的规模设定。预填充运行在 EP2 到 EP8，即在 GPU 显存足够的前提下最小的规模；解码运行在 EP64 到 EP128，即现有 GPU 所允许的最大规模。两者中注意力都采用[数据并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=data_parallelism)，每个 EP rank 配一个数据并行 rank，且两个阶段都不使用张量并行或[上下文并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=context_parallelism)<sup>[256](#note-deepinfer-qa-par)</sup>。

下图重绘了 DeepSeek 自己对解码阶段这两种配置的比较，每个点对应一个每 GPU 请求数。在每 GPU 64 个请求时，EP64 每 GPU 持有 7 个路由专家，以约每用户每秒 246 个 token 的速度解码约每 GPU 每秒 15,700 个 token；EP8 每 GPU 持有 52 个路由专家，对应数字约为 12,600 和 198，因此 EP64 下这两个数字都高出约 25%。在每 GPU 256 个请求时，两种配置几乎持平，每 GPU 每秒约为 26,300 和 24,900 个 token<sup>[257](#note-deepinfer-qa-wideep)</sup>。

![What does wider expert parallelism buy in decode?](pics/figure-63.webp)

图 4.3 · [本地交互图](pics/interactive.html#wide-ep-decode) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=wide-ep-decode)

这种宽度是有代价的。DeepSeek 给预填充和解码分配的 GPU 数量大致相当，因此在解码为 EP64 或更大时，值得运行的最小部署是 64 块 GPU 用于预填充，另加 64 块用于解码<sup>[258](#note-deepinfer-qa-unit)</sup>。一个 EP 实例的所有 GPU 还构成单一的通信域，因此一块 GPU 故障就会使整个实例宕掉，重启时 DeepSeek 会把 EP 组调整到仍然健康的 GPU 上<sup>[259](#note-deepinfer-ft)</sup>。

Megatron 在其默认的 coordinator 模式下以[专家并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=expert_parallelism)方式提供推理服务；direct 模式不接受大于 1 的 EP 大小。在专家并行下，只有当每个 EP rank 都在解码时，一步才会作为 CUDA graph 运行：只要任一 rank 的批次中含有预填充，所有 rank 都退回 eager 模式。在 RL 中，`--rl-inference-expert-model-parallel-size` 为 rollout 引擎单独指定 EP 大小，该引擎构建为一个独立的推理模型，训练器的权重会被重新装载进去。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/docs/mcore-inference-user-guide.md#L277-L278"><code>mcore-inference-user-guide.md#L277-L278</code></a> (EP needs coordinator mode)</summary>

```text
277  - *Required* for: HTTP serving (`serve`), expert parallelism (`EP > 1`),
278    multimodal inputs, streaming, and the lifecycle controls
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/inference/batch_dimensions_utils.py#L156-L161"><code>batch_dimensions_utils.py#L156-L161</code></a> (one prefill rank sends the EP group to eager)</summary>

```text
156  """Adjust CUDA graph batch dimensions for expert parallelism.
157
158  All-reduce-max the token count and non-decode flag across the EP group.
159  If any rank has a prefill (non-decode) step, all ranks fall back to eager
160  mode (return None) — the non-CG path handles variable token counts via
161  use_allgather_v. Otherwise return adjusted dims with the max token count.
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/config/rl_config.py#L140-L141"><code>rl_config.py#L140-L141</code></a> (rollout EP size)</summary>

```text
140  rl_inference_expert_model_parallel_size: int | None = None
141  """Degree of expert model parallelism for inference for RL."""
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L1965-L1993"><code>training.py#L1965-L1993</code></a> (separate inference model with its own parallelism)</summary>

```text
1965  if args.perform_rl_step:
1966      # RL inference doesn't support CP; when training uses CP>1, always build a
1967      # separate CP=1 inference model (CP ranks become extra DP replicas, dp*=cp).
1968      force_cp1_inference_model = args.context_parallel_size > 1
1969      if (
1970          args.rl_inference_tensor_model_parallel_size is not None
1971          or args.rl_inference_pipeline_model_parallel_size is not None
1972          or args.rl_inference_expert_model_parallel_size is not None
1973          or args.rl_inference_expert_tensor_model_parallel_size is not None
1974          or force_cp1_inference_model
1975      ):
1976          from megatron.core.inference.shards import build_inference_pg_collection
1977
1978          print_rank_0(
1979              "Building separate RL inference model with custom parallelism: "
1980              f"TP={args.rl_inference_tensor_model_parallel_size}, "
1981              f"PP={args.rl_inference_pipeline_model_parallel_size}, "
1982              f"CP={1 if force_cp1_inference_model else None}, "
1983              f"EP={args.rl_inference_expert_model_parallel_size}, "
1984              f"ExptTP={args.rl_inference_expert_tensor_model_parallel_size}"
1985          )
1986          inference_pg_collection = build_inference_pg_collection(
1987              args.world_size,
1988              tp_size=args.rl_inference_tensor_model_parallel_size,
1989              pp_size=args.rl_inference_pipeline_model_parallel_size,
1990              cp_size=1 if force_cp1_inference_model else None,
1991              ep_size=args.rl_inference_expert_model_parallel_size,
1992              expt_tp_size=args.rl_inference_expert_tensor_model_parallel_size,
1993              use_tp_pp_dp_mapping=args.use_tp_pp_dp_mapping,
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/rl/rl_utils.py#L810-L822"><code>rl_utils.py#L810-L822</code></a> (weights refit into it)</summary>

```text
810  # If we have separate training and inference models we to refit weights from the training model to the inference model.
811  has_separate_inference_model = inference_model is not None
812  if has_separate_inference_model:
813      # If the separate inference model weights were prefetched to CPU while idle, bring them
814      # back to GPU before refit/copy and before any CUDA-graph'd inference.
815      with nvtx_range("rl/prefetch-weights-to-gpu", time=True):
816          inf_core = unwrap_model(inference_model[0])
817          _maybe_prefetch_separate_inference_model_weights(inf_core, to_cpu=False)
818      swap_model_weights(
819          model,
820          inference_model,
821          args.refit_method,
822          execution_batch_bytes=args.refit_execution_batch_bytes,
```

</details>

</details>

> **Watch**
>
> DeepSeek 把宽 EP 在解码上的收益部分归功于"良好的 EPLB 支持"<sup>[256](#note-deepinfer-qa-par)</sup>，即其专家并行负载均衡器，因此要关注最慢 EP rank 的负载相对均值之比，DeepSeek 将其报告为 `moe_lb`。在热点专家存在冗余副本的情况下，DeepSeek 在解码时将其保持在 1.090<sup>[71](#note-deepinfer-eplb)</sup>。

> **Recommendation**
>
> 当需要的是解码速度，且拥有足以支撑宽部署的 GPU 时使用它：解码以 GPU 允许的最宽专家并行运行，预填充以显存容得下的最窄规模运行，正如 DeepSeek 对 V4.1-Flash 所做的那样，并为宽解码组配置冗余专家，使其最慢的 rank 贴近均值<sup>[256](#note-deepinfer-qa-par),[71](#note-deepinfer-eplb)</sup>。

更宽的专家组改变了每块 GPU 承担多少专家计算，但每块 GPU 仍然同时运行注意力和专家，尽管两者对它提出的需求并不相同。在推理时，共享 GPU 对你来说仍是放置它们的正确方式吗？

<a id="s-4-attention-ffn-disaggregation"></a>

### 注意力与 FFN 解耦

在共置布局中，专家并行组里的每块 GPU 都运行每一层的两半，即注意力和专家，但在解码期间这两半需要不同的资源。注意力持有的参数很少，却必须保留每个在途请求的键值缓存；专家持有大部分参数，且不保留任何按请求的状态<sup>[260](#note-step3-s3)</sup>。因此推理服务可以把注意力和专家放到不同的 GPU 上，各成一个池，并来回传递微批次，使一个池计算时另一个池正在处理上一个微批次。<sup>[旁注13](#aside-13)</sup>MegaScale-Infer 正是这样把每层之内的注意力与前馈网络模块解耦，其报告的单 GPU 吞吐量最高可达此前推理服务系统的 1.90 倍<sup>[261](#note-msi-abs)</sup>。

<a id="aside-13"></a>

> **旁注 13**　Megatron 的 `megatron/core/inference/disaggregation` 沿另一条界线切分：它把 KV 和 SSM 状态从预填充引擎交给解码引擎。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/docs/mcore-inference-user-guide.md#L130"><code>mcore-inference-user-guide.md#L130</code></a> (Megatron's disaggregation: prefill to decode, not attention to FFN)</summary>

```text
130  | **Disaggregation** | KV and SSM state handoff between prefill and decode engines over NIXL or NCCL, with resharding across mismatched TP/PP layouts. Refer to [Disaggregated Prefill and Decode](#disaggregated-prefill-and-decode) for what is and is not turnkey today |
```

</details>

</details>

下图画出 FastAFD 对 Qwen3-235B-A22B 的部署，即 28 块注意力 GPU 加 4 块专家 GPU，与 4 块 GPU 上的共置专家并行并列比较<sup>[262](#note-afd-ledger)</sup>。左侧比较两种布局下单块 GPU 所持有的内容：不带专家的注意力 GPU 有余量容纳更多请求的缓存，但专家 GPU 不持有任何请求的缓存，而每 GPU 请求数柱状条把两个池都计入。右侧沿一个解码步骤观察第二个微批次如何在第一个微批次前往专家侧时让注意力池保持忙碌。共置那一行同样用两个微批次与其全对全通信重叠，vLLM 将其作为 dual-batch overlap 提供<sup>[263](#note-vllm-dbo)</sup>。

![Does attention-FFN disaggregation decode more per GPU than colocated EP?](pics/figure-64.webp)

图 4.4 · [本地交互图](pics/interactive.html#attention-ffn-disaggregation) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=attention-ffn-disaggregation)

这能换来多少收益，取决于拿它与什么相比。按已发表的结果，FastAFD 的布局给出的单 GPU 吞吐量是共置 EP4 的 1.41×。美团的 Qiu 等人用分析模型重建了这一收益，随后在该模型中把两种布局都重新配置到相同的 72 GPU 预算下，比值降到 0.99×。在他们建模的全部设置中，同构 AFD 只在少数设置下提高了固定预算吞吐量<sup>[262](#note-afd-ledger)</sup>。Step-3 的头条数字——在同样 20 tokens/s 的解码目标下，每 GPU 每秒 4,039 个 token，对比 DeepSeek-V3 的 2,324 个——是拿两个不同的模型相互比较，因此并不能单独隔离出布局的作用<sup>[264](#note-step3-t8)</sup>。

训练在这里决定一件事：专家池需要服务多稀疏的模型。Step-3 把稀疏度定义为激活专家（含共享专家）与路由专家之比，并据此推导出专家池在保持计算受限、且通信与计算重叠的前提下所能服务的最稀疏 MoE。该下界随模型的宽度与深度上升；在 H800 上，以 DeepSeek-V3 的宽度与深度计算，该值为 0.058，而 Step-3 按约 0.08 训练<sup>[265](#note-step3-s54)</sup>。更稀疏的模型只能退回到大规模专家并行，或退回到 3.7 节的分组受限路由等路由约束<sup>[266](#note-step3-s55)</sup>。

> **Recommendation**
>
> 当你的推理引擎能把注意力与专家作为两个独立的 GPU 池运行，如 MegaScale-Infer 和 Step-3 的推理服务系统所做的那样，并且该布局优于按相同 GPU 数量重新配置的共置专家并行布局时，采用它——因为正是在这种比较下，已发表的收益在 Qiu 等人的模型中缩小到持平<sup>[262](#note-afd-ledger)</sup>。若计划以此方式提供服务，在确定专家数与 top-k 之前，先针对你的宽度、深度和硬件计算 Step-3 的下界，并让激活比例保持在该值之上<sup>[265](#note-step3-s54)</sup>。

注意力与专家在何处运行属于推理服务决策，但在 RL 后训练中，推理引擎还写出训练器所学习的 rollout。你能指望训练器把每个 token 送到 rollout 引擎所选中的同一批专家吗？

<a id="s-4-rl-routing"></a>

### RL 路由

RL 后训练把样本生成与梯度计算分开。rollout 引擎用自己的 kernel 生成样本，在 off-policy 或异步 RL 中，还使用比训练器落后一次或更多次更新的权重；而训练器会重算每个 token 以计算梯度。这些差异会改变 token 的概率，但在 MoE 中，它们还可能改变一个 token 经过哪些专家，于是训练器对一个样本从未走过的路径求导<sup>[267](#note-r3-engines),[268](#note-gspo-drift)</sup>。

每种成因都已被单独测量。Ma 等人在 Qwen3-30B-A3B 上用 [SGLang](https://github.com/sgl-project/sglang) 生成回复，再送入 Megatron：约 10% 的路由器选中了不同的专家，而 94% 的 token 至少在一层上存在差异<sup>[267](#note-r3-engines),[269](#note-r3-mismatch)</sup>。GSPO 的作者 Zheng 等人在 Qwen3-30B-A3B-Base 上测量了另一种成因：经过一次梯度更新后，同一条 rollout 所激活的专家中约有 10% 发生了变化<sup>[268](#note-gspo-drift)</sup>。这两个 10% 统计的是不同的东西：跨引擎不一致的路由器，以及在一次更新中发生变化的已激活专家。

Ma 等人的修正方案 R3 记录 rollout 选中的专家，并在训练器中重放它们。这消除了差距中路由所占的份额，但没有消除其余部分：训练-推理 KL 从 1.5e-3 降到 7.5e-4，接近稠密 Qwen3-8B 的 6.4e-4<sup>[270](#note-r3-kl)</sup>。在 Megatron 中，`--moe-enable-routing-replay` 让推理引擎记录每个请求的 top-k。随后，你的 RL 框架用 `set_replay_data` 在一次 `REPLAY_FORWARD` 传递之前把这些索引交回训练器。<sup>[旁注14](#aside-14)</sup>记录时要关闭引擎的异步调度，因为引擎拒绝两者同时启用。重放并不冻结路由器：在 `REPLAY_FORWARD` 中，它会在被重放的索引处收集自己当前的分数，因此其梯度流经 rollout 选中的那些专家，而非它自己会选中的专家。

<a id="aside-14"></a>

> **旁注 14**　第三个动作 `REPLAY_BACKWARD` 在反向传播期间由[激活重计算](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=activation_recomputation)重复前向传播时再次重放这些索引。

<details>
<summary>Megatron source</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/inference/inference_request.py#L786-L787"><code>inference_request.py#L786-L787</code></a> (rollout's indices per request)</summary>

```text
786  # routing_indices is reconstructed from per-block storage when a request finishes.
787  routing_indices: Optional[np.ndarray] = None
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/docs/api-guide/router_replay.md#L70-L80"><code>router_replay.md#L70-L80</code></a> (<code>set_replay_data</code>, then <code>REPLAY_FORWARD</code>)</summary>

```text
70  1.  **Enable & Instantiate**
71      - Create one `RouterReplay` instance per MoE router layer when building the model.
72      - Optionally use the global helpers to set/clear actions across all layers.
73  2.  **Record Routing Decisions**
74      - Set action: `RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)`.
75      - Run the model; retrieve per-layer indices via `RouterReplay.get_recorded_data()` and persist.
76  3.  **Forward Replay**
77      - Load indices and distribute: `RouterReplay.set_replay_data(list_of_tensors)`.
78      - Set action: `RouterReplay.set_global_router_replay_action(RouterReplayAction.REPLAY_FORWARD)`.
79      - Run the model; dynamic top‑k is bypassed and target indices are used.
80  4.  **Backward Replay**
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_replay.py#L13-L15"><code>router_replay.py#L13-L15</code></a> (<code>REPLAY_BACKWARD</code> under recomputation)</summary>

```text
13  RECORD = "record"  # Record the topk indices for replay
14  REPLAY_FORWARD = "replay_forward"  # Replay the recorded topk indices for forward pass
15  REPLAY_BACKWARD = "replay_backward"  # Replay topk indices for re-compute during backward pass
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_replay.py#L161-L182"><code>router_replay.py#L161-L182</code></a> (record, or gather replayed indices)</summary>

```text
161  if self.router_replay_action == RouterReplayAction.RECORD:
162      probs, top_indices = default_compute_topk(
163          scores, topk, num_groups=num_groups, group_topk=group_topk
164      )
165      self.record_indices(top_indices)
166      return probs, top_indices
167  elif self.router_replay_action == RouterReplayAction.REPLAY_FORWARD:
168      top_indices = self.target_topk_idx
169      # Ensure indices are on the correct device
170      top_indices = top_indices.to(scores.device)
171      # Gather the scores for the replayed indices to get the probabilities
172      probs = scores.gather(1, top_indices)
173      return probs, top_indices
174  elif self.router_replay_action == RouterReplayAction.REPLAY_BACKWARD:
175      top_indices = self.replay_backward_list.pop(0)
176      # Ensure indices are on the correct device
177      top_indices = top_indices.to(scores.device)
178      # Gather the scores for the replayed indices to get the probabilities
179      probs = scores.gather(1, top_indices)
180      return probs, top_indices
181  else:
182      return default_compute_topk(scores, topk, num_groups, group_topk)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L899-L907"><code>moe_utils.py#L899-L907</code></a> (top-k hands off to replay)</summary>

```text
899  def compute_topk(scores, topk, num_groups=None, group_topk=None):
900      # Default behavior if no replay is active
901
902      if router_replay is None:
903          return _compute_topk(scores, topk, num_groups=num_groups, group_topk=group_topk)
904      else:
905          return router_replay.get_replay_topk(
906              scores, topk, num_groups, group_topk, _compute_topk
907          )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/inference/engines/dynamic_engine.py#L1863-L1864"><code>dynamic_engine.py#L1863-L1864</code></a> (recording refused with async scheduling)</summary>

```text
1863  if model_config.moe_enable_routing_replay:
1864      raise ValueError("Async scheduling does not support routing replay.")
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/docs/mcore-inference-user-guide.md#L133-L149"><code>mcore-inference-user-guide.md#L133-L149</code></a> (batch-invariant mode for the train-inference mismatch)</summary>

```text
133  > **Batch-invariant kernels (training and inference log-prob consistency).** Standard
134  > GEMM, attention, and norm kernels can produce slightly different numerics depending
135  > on batch composition, which shows up as log-prob mismatch between training and
136  > inference. This mismatch is a real source of error and instability in RL. Megatron Inference
137  > offers *batch-invariant kernels* whose outputs do not depend on how requests are
138  > batched, so per-token log-probs match between the training and inference forward
139  > passes.
140  >
141  > Enable it with `batch_invariant_mode` on the model's `TransformerConfig` — it
142  > is *not* an `InferenceConfig` field, so it must be set when you build the
143  > model, not on the engine config. Two companion fields tune it:
144  > `batch_invariant_backend` (`te_native` by default, or `deepgemm` / `triton`)
145  > selects the GEMM backend, and `batch_invariant_collective` (`ordered` by
146  > default, or `multimem`) selects the cross-rank expert-combine reduction.
147  >
148  > Both dense and MoE models are supported. Batch-invariant MoE supports BF16 and
149  > MXFP8 squared-ReLU/SwiGLU experts, requires unfused permute/unpermute, and under
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L3770-L3803"><code>transformer_config.py#L3770-L3803</code></a> (batch-invariant requirements)</summary>

```text
3770  assert self.params_dtype == torch.bfloat16, (
3771      "Batch invariant mode supports BF16 model parameters only; "
3772      f"got {self.params_dtype}."
3773  )
3774  assert (
3775      self.attention_backend == AttnBackend.flash
3776  ), "Batch invariant mode only supports FlashAttention (--attention-backend flash)"
3777  # The training (TransformerEngine) and inference attention paths must run
3778  # the same FlashAttention kernel, so the version cannot be left to each
3779  # path's autodetection. FlashAttention-2 is excluded because it does not
3780  # expose the fixed num_splits schedule the batch-invariant kernels require.
3781  assert self.flash_attention_version in (3, 4), (
3782      "Batch invariant mode requires --flash-attention-version 3 or 4 so the "
3783      "training and inference attention paths run the same batch-invariant "
3784      f"FlashAttention kernel (got {self.flash_attention_version})."
3785  )
3786  # Context parallelism routes through TE's FA2 fwd/bwd kernels directly, which
3787  # cannot be pinned to another version; dropout is not batch-invariant.
3788  assert (
3789      self.context_parallel_size == 1
3790  ), "Batch invariant mode does not support context parallelism"
3791  assert (
3792      self.attention_dropout == 0.0
3793  ), "Batch invariant mode does not support attention dropout"
3794  if (self.num_moe_experts or 0) > 0:
3795      from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
3796          HAVE_DEEPGEMM_BF16,
3797      )
3798
3799      if self.transformer_impl != "inference_optimized":
3800          assert self.moe_token_dispatcher_type == "alltoall", (
3801              "Batch-invariant MoE training requires "
3802              "moe_token_dispatcher_type='alltoall'."
3803          )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/transformer_config.py#L1337-L1341"><code>transformer_config.py#L1337-L1341</code></a> ("will significantly affect speed")</summary>

```text
1337  batch_invariant_mode: bool = False
1338  """If true, uses batch-invariant kernels that provide deterministic forward execution regardless
1339     of batch size. This ensures bitwise identical results when the same inputs are processed
1340     in different batch configurations. This will significantly affect speed of
1341     training and inference as the kernels are not full optimized.
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/rl/rl_utils.py#L521-L533"><code>rl_utils.py#L521-L533</code></a> (train-inference probability metrics)</summary>

```text
521      group_stats: Statistics object to update with computed metrics
522  """
523  n_elems = mask.sum()
524  if n_elems > 0:
525      ratios = (old_logprobs - inference_logprobs).exp()[mask]
526      abs_diffs = (old_logprobs.exp() - inference_logprobs.exp()).abs()[mask]
527
528      group_stats.min_piold_to_inf_prob = ratios.min().item()
529      group_stats.max_piold_to_inf_prob = ratios.max().item()
530      group_stats.mean_piold_to_inf_prob = (ratios.sum() / n_elems).item()
531      group_stats.min_inf_train_prob_abs_diff = abs_diffs.min().item()
532      group_stats.max_inf_train_prob_abs_diff = abs_diffs.max().item()
533      group_stats.mean_inf_train_prob_abs_diff = (abs_diffs.sum() / n_elems).item()
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/rl/rl_utils.py#L1991-L2001"><code>rl_utils.py#L1991-L2001</code></a> (train-inference gap logged)</summary>

```text
1991  metrics = {
1992      'min_piold_to_inf_prob': group_stats.min_piold_to_inf_prob,
1993      'max_piold_to_inf_prob': group_stats.max_piold_to_inf_prob,
1994      'mean_piold_to_inf_prob': group_stats.mean_piold_to_inf_prob,
1995      'min_inf_train_prob_abs_diff': group_stats.min_inf_train_prob_abs_diff,
1996      'max_inf_train_prob_abs_diff': group_stats.max_inf_train_prob_abs_diff,
1997      'mean_inf_train_prob_abs_diff': group_stats.mean_inf_train_prob_abs_diff,
1998      'min_inf_prob': group_stats.min_inf_prob,
1999      'max_inf_prob': group_stats.max_inf_prob,
2000      'mean_inf_prob': group_stats.mean_inf_prob,
2001  }
```

</details>

</details>

下图模拟了一个玩具 MoE 层，512 个 token、16 个专家中取 4 个，其 rollout 用自身的数值计算路由，且落后训练器一次更新，每种成因都按上文的测量结果缩放。在自行路由的训练器与重放的训练器之间，中间一行冻结路由器矩阵。左侧把训练器为某个 token 运行的专家与 rollout 的选择相比较；右侧追踪专家与 rollout 不同的 token 占比：在玩具设置里，训练器自行路由时该占比居高不下，冻结路由器仍会留下由数值差异和路由器输入变化所带来的份额，而重放按构造将其降为零。

![Router freezing or routing replay: which matches the rollout’s experts?](pics/figure-65.webp)

图 4.5 · [本地交互图](pics/interactive.html#router-drift) · [原站交互图](https://leonyuhe.github.io/moe-handbook-zh/viz/index.html?c=router-drift)

已公开的 RL 配方在这一选择的两侧都有。DeepSeek-V3.2、MiMo-V2-Flash 和 Instella-MoE 在训练器中重放 rollout 的路由<sup>[271](#note-v32-keep-routing),[272](#note-mimo-r3),[273](#note-instella-r3)</sup>，而 Kimi K2.5 与 Mellum 2 没有描述重放，而是在损失中处理这一失配：对概率比漂移过大的 token 屏蔽其梯度<sup>[274](#note-k25-mask),[275](#note-mellum2-icepop)</sup>。

重放能否兑现为奖励收益仍然有争议。在 Ma 等人基于 Qwen3-30B-A3B 的对比中，不带重放的 GRPO 在三种设置下全部崩溃，带截断重要性采样的 GRPO 在两种设置中的一种崩溃，而带重放的运行无一崩溃<sup>[276](#note-r3-t1)</sup>，他们报告训练稳定性与性能均有显著提升<sup>[267](#note-r3-gains)</sup>。Zheng 等人随后的一项 Qwen 研究在 on-policy 训练中没有看到 R3 带来收益<sup>[277](#note-qwen-rl-r3)</sup>，在 He 等人的运行中，重放在 Moonlight-16B-A3B 上得分低于普通 GRPO，但在 Qwen 的 30B-A3B 模型上并非如此<sup>[278](#note-esrl-t1)</sup>。rollout 中的额外开销很小，存储路由带来的延迟增加不到 3%<sup>[279](#note-r3-overhead)</sup>。曾使用重放的 GSPO 作者列出额外的内存与通信开销，以及可能对模型容量构成的限制，并放弃重放，改用序列级重要性比<sup>[268](#note-gspo-replay)</sup>。

TRL 在不使用重放的情况下处理同样的不匹配。在其 `GRPOConfig` 中，`importance_sampling_level="sequence"` 给出 GSPO 的序列级比值，而默认开启的 `vllm_importance_sampling_correction` 在训练器与 [vLLM](https://github.com/vllm-project/vllm) 的概率之间应用重要性采样比值，并把比值落在设定范围之外的序列屏蔽掉<sup>[280](#note-trl-is)</sup>。

重放没有处理的那部分差距中，有一部分来自内核自身，Megatron 用 `--batch-invariant-mode` 针对这一点：其文档把批不变内核说明为训练与推理之间对数概率不匹配的修复方案，即“RL 中真实存在的误差与不稳定来源”。该模式需要 flash attention 3 或 4，并且对 MoE 训练还需要 `alltoall` 调度器，Megatron 警告它“会显著影响速度”。在我们那个 64 专家的 MoE 上，使用较旧的 Megatron commit 时，开启该模式的两次运行在全部 12 次迭代中打印出相同的损失与梯度范数，而它在迭代时间上的开销无法与运行之间的波动区分开。rollout 权重落后训练器一个更新是另一类原因，批不变模式对此并不处理<sup>[268](#note-gspo-drift)</sup>。

DeepSeek 的生产推理服务引擎 DeepInfer 提供同样的选项：设置 `DEEPINFER_BATCH_INVARIANT=1` 时，它在不同批次组成下保持模型结果一致；配合 `DEEPINFER_ENABLE_MTP_VARLEN=0` 与每个请求固定的随机种子，它以确定性方式采样，且仅在 NVIDIA GPU 上可用<sup>[281](#note-deepinfer-bi)</sup>。

StepFun 为 Step 5 Preview 所做的 RL 同时采用这两种补救手段。在使用当前权重的 rollout 时，它对齐训练与推理算子，直到两者的对数概率逐位一致，开销低于 10%。在使用过期 rollout 时，它重放被路由到的专家，包括其索引与系数，并冻结路由器，对 actor 与参考策略一视同仁。这比 Megatron 的重放走得更远：后者会根据路由器当前的分数重新计算重放索引处的权重<sup>[282](#note-step5-rl)</sup>。

NVIDIA 面向 Nemotron 3 Super 与 Ultra 的 NeMo-RL 方案，在 rollout 最多落后训练器一个更新的异步 RL 中冻结路由器矩阵，同时继续更新 Megatron 加到分数上、仅用于选择专家的均衡偏置<sup>[283](#note-nemorl-freeze)</sup>。该偏置每一步都在变化，因此即便矩阵冻结，专家选择仍会改变——图中标为冻结的那一行没有体现这种漂移。

量化的 rollout 激活会扩大同一差距。Qwen 的 Zhuge 等人运行了 NVFP4 rollout，权重与激活均为 4 bit，对照 BF16 训练器，训练在约 150 步后崩溃。他们对比了仅量化权重的 rollout 与仅量化激活的 rollout，把崩溃归因于量化的激活而非权重<sup>[284](#note-quads)</sup>。

> **Watch**
>
> 真正造成伤害的不匹配，会表现为一次学得很差或直接崩溃的 RL 运行<sup>[276](#note-r3-t1)</sup>。信号是训练与推理之间的概率差距，体现在 Megatron 的 RL 循环向 W&B 记录的两个指标上：`mean_inf_train_prob_abs_diff`，即训练器与 rollout 概率之间的平均绝对差；以及 `max_piold_to_inf_prob`，即训练器概率相对 rollout 概率的最大比值。若想单看路由所占的那一份，可把 Megatron 推理引擎记录的 `routing_indices` 与训练器自己离线算出的 top-k 作比较。

> **Recommendation**
>
> 当 MoE 的 RL 运行中训练器与 rollout 引擎在路由上不一致时使用它——不一致可能来自彼此独立的引擎，也可能在 off-policy 或异步 RL 中来自落后于训练器的 rollout 权重。重放消除了这一不一致，但其奖励收益仍有争议：Ma 等人报告有收益，而 Qwen 的 on-policy 研究没有看到收益。先测量有多少路由器不一致，再比较启用与不启用重放时的学习情况，然后决定是否保留。如果你还量化了 rollout，先尝试只量化权重，因为在 Zhuge 等人的运行中，导致崩溃的是量化的激活。

至此，你已经把一个 MoE 从最初的稠密基线，一路经过推理服务，带入 RL 循环。这一路上哪些选择可以视为已有定论，哪些仍然开放？

<a id="s-5"></a>

## 5. 结论

我们从一次稠密训练出发，逐项拆解 MoE 层，随后跟随训练好的模型进入推理服务与 RL 后训练。现在你可以在信任一个集群之前先测试它，可以在相同的数据与启动脚本上训练一个稠密基线和一个 MoE，并让两次运行足够可复现以便对比。第 3 章为这一层的每个部分——从路由器的分数到全对全通信——配了一个观察信号和一条建议。附录 [A.2](#s-a-2) 走的是相反方向，从仪表盘上的症状回溯到其背后的配置。

下面的代码块汇集了各章推荐的每一个 flag，每条都带注释说明是哪一节主张它：被注释掉的行只在某个条件下成立，或用于替换其上方的某一行；尖括号中的值由你来定。请从你自己的启动脚本出发，一组一组地引入，每引入一组都与前一次运行对比测量，因为每条建议都来自它自己的设置，它们的收益未必能相加。

<details>
<summary>按章节列出的全部推荐 flag</summary>

```bash
# 2.1 Test your hardware
--gpu-sniff-test-interval <n>               # 2.1: GPU and EP all-to-all check every n iters

# 2.2 Build your image (EFA on AWS P5)
# 2.2, 3.7: EFA libraries first, or NCCL quietly falls back to sockets
export LD_LIBRARY_PATH=/opt/amazon/ofi-nccl/lib:/opt/amazon/efa/lib:${LD_LIBRARY_PATH:-}
export NCCL_NET_PLUGIN=ofi                  # 2.2: by name; a path left NCCL on sockets
export FI_PROVIDER=efa                      # 2.2
export FI_EFA_USE_DEVICE_RDMA=1             # 2.2
export NCCL_SOCKET_IFNAME='^lo,docker0,veth_def_agent'  # 2.2: adapt to your interfaces
export NCCL_DEBUG=INFO                      # 2.2, 3.7: want "Using network Libfabric"

# 2.5 Your first MoE
# --deterministic-mode                      # 2.5: to compare runs or chase a NaN;
# export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 #   also drop --cross-entropy-loss-fusion

# 3.0 Monitoring
--moe-per-layer-logging                     # 3.0, 3.5: router losses per layer
--save <dir> --save-interval <m>            # 3.0: token counts and dumps go here
--save-tokens-per-expert-interval <n>       # 3.0, 3.3: tokens per expert, MaxVio
--log-throughput --log-params-norm          # 3.0: TFLOP/s, parameter norm
--log-num-zeros-in-grad --log-max-attention-logit  # 3.0: run health
# --moe-routing-trace-path <dir> --moe-routing-trace-max-training-iters <n>
# --cuda-graph-impl none                    # 3.0: bounded routing trace; hooks skip graphs
# --save-activations-interval <n>           # 3.0, 3.4: expert output norms; sample sparsely

# 3.1 Router scoring
--moe-router-dtype fp32                     # 3.1: bf16 ties can flip experts
# --moe-router-score-function sigmoid       # 3.1, 3.3: needed by the expert bias
# --moe-router-pre-softmax                  # 3.1: softmax at top-1, else no router gradient
# --moe-z-loss-coeff 1e-3                   # 3.1: softmax router whose logits drift up

# 3.2 Routing strategy
# --moe-num-hash-layers <n>                 # 3.2: only to reproduce DeepSeek-V4;
#                                           #   load a fixed table, not the placeholder

# 3.3 Load balancing
--moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3  # 3.3 Aux loss
# --moe-router-force-load-balancing         # 3.3, 3.7: control run only, never train
# --moe-router-load-balancing-type global_aux_loss  # 3.3 Scope: domain experts, +5.8% step
# 3.3 Loss-free bias, in place of the aux_loss line:
# --moe-router-enable-expert-bias --moe-router-score-function sigmoid
# --moe-router-bias-update-rate <rate>      # tune to expert count; 1e-3 coarse past 128
# --moe-router-load-balancing-type seq_aux_loss --moe-aux-loss-coeff 1e-4  # DeepSeek-V3
# --moe-router-load-balancing-type quantile_balancing  # 3.3 Quantile: no aux loss,
#                                           #   router fusion or group-limited routing

# 3.4 Experts
# 2.5 shape; 3.4 Count and size: finer experts help, up to a point
--num-experts 64 --moe-ffn-hidden-size 1024 --moe-router-topk 8
# --moe-latent-size <l>                     # 3.4 Latent MoE: more experts, same traffic
# --moe-use-norm-before-up-proj             # 3.4: Kimi K3's fix for latent blow-ups
# --moe-shared-expert-intermediate-size 1024  # 3.4: routed width, top-k one lower
# --activation-func-clamp-value 10          # 3.4 Activation: if expert norms diverge
# --activation-func-tanh-clamp-scale 4 --activation-func-tanh-clamp-scale-linear 25
#                                           # 3.4: Kimi K3's SiTU-GLU, Megatron Core v0.20 on

# 3.5 Block layout
# --moe-layer-freq "([0]+[1]*15)"           # 3.5: leading dense layer, fewer all-to-alls
# --moe-shortcut-connection --moe-shortcut-parallel  # 3.5 Block wiring: hybrid stack;
#                                           #   no FSDP, CUDA graphs or full recompute

# 3.6 Training
# --moe-use-upcycling --moe-upcycling-granularity 8  # 3.6: first run only, 2.5's two fixes
# --optimizer muon --muon-extra-scale-factor 0.2     # 3.6 Optimizer: 1.0 diverged; no FSDP
# --moe-router-skip-muon                    # 3.6: router on Adam, Megatron Core v0.20 on
# --mtp-num-layers 1 --mtp-loss-scaling-factor 0.1   # 3.6 MTP
# --pipeline-model-parallel-layout <layout> # 3.6: place the MTP layer under PP
# --timing-log-level 2 --timing-log-option all       # 3.6: find the slowest PP stage
--rerun-mode validate_results               # 3.6 Stability: the default; keep it

# 3.7 Systems
# --profile --profile-step-start <a> --profile-step-end <b> --profile-ranks <r>
#                                           # 3.7 Profiling: one step per new config
# --moe-permute-fusion                      # 3.7: if permute and copy kernels show
--expert-model-parallel-size 8              # 3.7 Interconnect: EP inside one node
# --overlap-moe-expert-parallel-comm --delay-wgrad-compute  # 3.7 Overlap: exposed
#                                           #   all-to-all; no full recompute, VPP under PP
# --recompute-granularity selective --recompute-modules layernorm moe_act
# --fine-grained-activation-offloading --offload-modules core_attn attn_proj expert_fc1
#                                           # 3.7 Memory: when the overlap does not fit
# --activation-offload-fraction <f>         # 3.7: lower it if step time grows
# --moe-token-dispatcher-type flex --moe-router-num-groups <nodes> --moe-router-group-topk <g>
#                                           # 3.7 Group-limited: EP across nodes, DeepEP
# --moe-expert-capacity-factor <cf> --moe-pad-expert-input-to-capacity
#                                           # 3.7 Capacity: memory short; dropless to fine-tune
# --fp8-format <fmt> --fp8-recipe blockwise # 3.7 Precision: Hopper; mxfp8 on Blackwell
# --moe-router-padding-for-quantization     # 3.7: aligned counts for quantized GEMMs
# --moe-dispatch-fwd-dtype mxfp8 --moe-combine-bwd-dtype mxfp8  # 3.7: ncclep, Blackwell

# 4 From training to serving
# --fp4-format e2m1                         # 4 Low-bit: NVFP4 on Blackwell, not with FP8
# --rl-inference-expert-model-parallel-size <n>  # 4: rollout engine's own EP size
# --moe-enable-routing-replay               # 4 RL routing: rollout and trainer disagree
# --batch-invariant-mode                    # 4: kernels' share of the mismatch; slow
```

</details>

仍有许多问题悬而未决。我们对大规模训练 MoE 的认知，大多来自开放权重模型的技术报告，而报告展示的是一个团队最终交付了什么：很少展示它尝试过又放弃的东西，或那个最终定下某个选择的运行。上面许多建议都建立在某一个实验室设置中的一次消融之上，而每一项都是在另一种规模、另一份数据或另一个集群上值得重跑的实验。如果你做了这样的实验，请连同配置与日志一起发布，包括负面结果：下一个团队正是借此从你的经验出发，而不是从零开始。你可以在本文的[讨论页](https://huggingface.co/spaces/huggingface/moe-blogpost/discussions)分享你的结果，或询问我们的做法。

希望本文能为你的下一次 MoE 训练省下几天时间——我们的那次训练正是这样花掉的。

<a id="s-5-acknowledgements"></a>

### 致谢

我们感谢 [Antoine Bosselut](https://huggingface.co/atcbosselut)、[Martin Jaggi](https://huggingface.co/mjaggi) 以及 Swiss AI 团队为本文提供了部分算力，并在过程中进行了富有洞见的交流。我们也感谢 [Thibaud Frere](https://huggingface.co/tfrere) 在图表方面给予的帮助。

<a id="s-a"></a>

## 附录

<a id="s-a-1"></a>

### A.1 监控详解

本附录给出第 3 章“观察要点”背后的命令与计算。路由器统计描述工作量的分布，路由追踪保留单个专家的选择，激活转储展示专家产出了什么。运行级日志把这些测量与损失、耗时和显存放在一起。

这些配方针对 [Megatron](https://github.com/NVIDIA/Megatron-LM) 的 commit `d6316eb45`。每次采集都要保留配置与 rank 布局：它们决定了应如何解释本地专家 id、token 位置和路由分数。请在较短的诊断运行中采集追踪与激活，与吞吐量测量分开进行。

<details>
<summary>Code</summary>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L691-L700"><code>router.py#L691-L700</code></a> (aux loss, one slot per layer)</summary>

```text
691  layer_number = self._get_metric_layer_number()
692
693  get_moe_metrics_tracker().record(
694      aux_loss_name,
695      aux_loss / aux_loss_coeff,
696      layer_number,
697      num_layers,
698      reduce_group=reduce_group,
699      needs_dp_avg=needs_dp_avg,
700  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router.py#L805-L811"><code>router.py#L805-L811</code></a> (z-loss, one slot per layer)</summary>

```text
805  get_moe_metrics_tracker().record(
806      "z_loss",
807      z_loss / moe_z_loss_coeff,
808      layer_number,
809      num_layers,
810      avg_group=self.tp_dp_cp_group,
811  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_logging.py#L392-L404"><code>moe_logging.py#L392-L404</code></a> (per-layer scalars)</summary>

```text
392  for name in metric_names:
393      if name not in self._metrics:
394          continue
395
396      values = self._metrics[name].values.float() * loss_scale
397      is_sparse = percentiles is not None and name in percentiles
398      for i, val in enumerate(values.tolist()):
399          if is_sparse and val == 0:
400              continue
401          if writer is not None:
402              writer.add_scalar(f"moe/{name}_layer_{i}", val, iteration)
403          if wandb_writer is not None:
404              wandb_writer.log({f"moe/{name}_layer_{i}": val}, iteration)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py#L217-L221"><code>router_trace.py#L217-L221</code></a> (hook on every router)</summary>

```text
217  for chunk in model:
218      unwrapped = unwrap_model(chunk)
219      for module_name, module in unwrapped.named_modules():
220          if isinstance(module, TopKRouter):
221              handle = module.register_forward_hook(self.make_hook(module_name))
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py#L353-L365"><code>router_trace.py#L353-L365</code></a> (routing map to top-k ids)</summary>

```text
353  if second.dtype == torch.bool:
354      topk = getattr(module, "topk", None)
355      if topk is None:
356          return
357      num_tokens = second.shape[0]
358      _, expert_idx = second.nonzero(as_tuple=True)
359      if expert_idx.numel() != num_tokens * topk:
360          return
361      top_indices = expert_idx.view(num_tokens, topk)
362  else:
363      top_indices = second
364
365  top_indices_cpu = top_indices.detach().to("cpu", torch.int32, non_blocking=True)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py#L383-L395"><code>router_trace.py#L383-L395</code></a> (logits recomputed, saved bf16)</summary>

```text
383  if self.capture_logits:
384      hs_for_gating = self._extract_hidden_state(inputs, num_tokens)
385      gating_fn = getattr(module, "gating", None)
386      if hs_for_gating is not None and callable(gating_fn):
387          try:
388              with torch.no_grad():
389                  logits = gating_fn(hs_for_gating)
390              if isinstance(logits, tuple):
391                  logits = logits[0]
392          except Exception:
393              logits = None
394          if torch.is_tensor(logits) and logits.shape[0] == num_tokens:
395              logits_cpu = logits.detach().to("cpu", dtype=torch.bfloat16).contiguous()
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/training.py#L5387-L5393"><code>training.py#L5387-L5393</code></a> (params norm)</summary>

```text
5387  if _should_compute_params_norm(args, iteration, is_first_iteration):
5388      # Cross-rank param L2 norm (--log-params-norm): a full-model reduction
5389      # + all-reduce that BLOCKS the training loop -- exposed goodput cost
5390      # (~1.5s cold on the first iteration, ~10ms steady). Kept as a real
5391      # cost span (it stalls the critical path), unlike passive monitors.
5392      with _otel_managed_span('step', 'megatron.train.params_norm', is_goodput_span=True):
5393          params_norm = calc_params_l2_norm(model, pg_collection=pg_collection)
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/optimizer/clip_grads.py#L282-L288"><code>clip_grads.py#L282-L288</code></a> (zeros in the gradient)</summary>

```text
282  if grad_not_none and is_not_shared and is_not_tp_duplicate and is_not_gtp_duplicate:
283      grad_obj = getattr(param, grad_attr)
284      data_parallel_group = get_data_parallel_group_if_dtensor(grad_obj, data_parallel_group)
285      grad = to_local_if_dtensor(grad_obj).detach()
286      num_zeros = grad.numel() - torch.count_nonzero(grad)
287      num_zeros -= _gtp_pad_zero_count(param, grad)  # exclude structural GTP padding
288      total_num_zeros = num_zeros + total_num_zeros
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/optimizer/qk_clip.py#L30-L40"><code>qk_clip.py#L30-L40</code></a> (max attention logit)</summary>

```text
30  torch.distributed.all_reduce(
31      transformer_layer.self_attention.core_attention.current_max_attn_logits,
32      op=torch.distributed.ReduceOp.MAX,
33      group=parallel_state.get_data_parallel_group(with_context_parallel=True),
34  )
35  log_max_attention_logit = max(
36      log_max_attention_logit,
37      torch.max(
38          transformer_layer.self_attention.core_attention.current_max_attn_logits
39      ).item(),
40  )
```

</details>

<details>
<summary><a href="https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/distributed/param_and_grad_buffer.py#L396-L406"><code>param_and_grad_buffer.py#L396-L406</code></a> (NaN grad stops the run)</summary>

```text
396  grad_norm = self.buckets[i].grad_data.norm(p=2)
397  # check for NaN, Inf and unexpectedly large grads
398  if check_for_nan_or_inf:
399      rerun_state_machine.validate_result(
400          result=grad_norm,
401          rejection_func=torch.isnan,
402          message=f"found NaN in local grad norm for bucket #{i} "
403          f"in backward pass before data-parallel communication collective",
404          tolerance=0.001,  # 0.1% tolerance to account for non-deterministic FA backward
405          fatal=True,
406      )
```

</details>

我们的脚本：[`router_watch.py`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-router_watch-py) 读取 token 计数和路由追踪，并在运行中的路由器上检查 fp32 翻转；[`expert_watch.py`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-expert_watch-py) 读取激活转储；[`expert_watch_hooks.py`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-expert_watch_hooks-py) 对一次运行中的前向做采样；它们的命令与采集方法都写在正文中相应指标的旁边。

</details>

<a id="s-a-1-router-stats"></a>

#### 路由器统计

##### 逐层损失

启用 `--moe-per-layer-logging`，并使用 [Trackio](https://huggingface.co/docs/trackio) 启动器（来自 [2.4](#s-2-4)），以记录每一层的辅助损失与 z-loss。Megatron 记录配置中启用的那些损失，并已除以各自的系数。使用专家偏置做均衡的运行，只要启用了这些损失，仍会报告按序列的辅助损失或 z-loss。

当概率被压平时，即使 token 计数并不均匀，辅助损失也可能读到 1（[3.3](#s-3-3)），因此要直接用 token 计数来度量负载。Z-loss 描述 logits 的尺度：其记录值的平方根给出跨 token 的 logsumexp 的 RMS。

##### 专家计数与 MaxVio

要保存每个本地专家处理的 token 数，请在训练命令中加入以下 flag：

```bash
--save run/ \
--moe-grouped-gemm \
--save-tokens-per-expert-interval 100
```

作用于分组线性层的 hook 会写出 `run/tokens_per_expert/rank*.jsonl`。每条记录标识一个迭代与一个层，其中的 `tpe` 列表为每个被捕获的微批给出一个计数向量。解码器层与 MTP 层各有独立的标识。这些向量描述分发之后本地专家的负载（[`activation_logging.py`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/activation_logging.py)）。

对于专家计数向量 c，MaxVio 度量最繁忙专家的负载相对均值超出多少<sup>[52](#note-lossfree-maxvio)</sup>：

Calculation

```text
MaxVio = max(c) / mean(c) - 1
```

例如，计数 `[2, 2, 4, 0]` 的均值为 2，MaxVio 为 1：最繁忙的专家收到了平均负载的两倍。计数为零的专家仍计入该均值，必须留在计算中。负载均匀时为 0；全零向量的 MaxVio 无定义。

在计算该指标之前，先选定聚合范围：

- <b>微批：</b>按全局专家 id 顺序，把跨一个专家并行（EP）组的本地专家向量拼接起来。
- <b>全局批：</b>把每个专家的计数在微批与相互独立的数据副本上求和，再由所得向量计算 MaxVio。
- <b>序列：</b>使用单个路由选择与序列边界，如“路由诊断”一节所述。

对微批 MaxVio 取平均并不能得到全局批 MaxVio。专家可能在每个微批内负载不均，而在整个批上却是均衡的（[3.3](#s-3-3)）。聚合还必须保留层的标识：把各流水线 stage 与 MTP 深度分开。[Interleaved pipeline](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=interleaving_stages) 的 chunk 会复用本地层 id，而保存的记录无法区分它们（[`activation_logging.py#L131-L134`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/training/activation_logging.py#L131-L134)），因此采集时要关闭交错。[激活重计算](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=activation_recomputation)可能重复调用 hook，因此应在不重计算的情况下采集，或为原始前向保留标识符。

[`router_watch.py`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-router_watch-py) 读取器通过一张显式的 rank 到全局专家 id 的映射来拼接计数文件。对于持有四个专家的两个 rank，把 `{"0": [0, 1], "1": [2, 3]}` 保存为 `experts.json`，然后运行：

```bash
python3 scripts/router_watch.py counts run/tokens_per_expert \
    --num-experts 4 --ranks 0 1 \
    --expert-map experts.json --pool-ranks
```

`--pool-ranks` 声明所选文件包含同一层的独立工作，且已去除张量并行的重复。对于按 micro-batch 的测量，需保留在各 rank 之间匹配已捕获前向所需的标识。

##### 每个 rank 的负载

把放置在每个 EP rank 上的专家计数相加，再将最繁忙的 rank 与均值比较。要把它与专家 MaxVio 并读：多个繁忙专家被放在同一块 GPU 上时，工作会向那里集中（[3.3](#s-3-3)，[3.7](#s-3-7)）。

启用容量限制或 padding 时，grouped GEMM 的计数描述的是这些操作之后的工作量。要测量原始需求，应使用路由器未经 padding 的分配结果。

<a id="s-a-1-routing-diagnostics"></a>

#### 路由诊断

##### 捕获专家选择

若要做一次短时捕获，在训练命令中加入以下 flag，并把 `trace_steps` 换成要捕获的迭代次数：

```bash
--moe-routing-trace-path trace/ \
--moe-routing-trace-max-training-iters trace_steps \
--cuda-graph-impl none
```

该 hook 在分发之前记录被选中的专家 id。加上 `--moe-routing-trace-capture-logits` 可保存 logits 文件，或加上 `--moe-routing-trace-capture-hidden-states --moe-routing-trace-dump-weights` 保存隐藏状态与路由器权重。这些捕获会写入磁盘，且 Python hook 要求以 eager 模式执行。

专家 id 遵循路由映射的顺序，因此当某项指标需要排在最前的专家时，应按重建的权重排序。丢弃可能导致整条记录被跳过。应把这种缺口视为一次缺失的观测（[`router_trace.py`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/router_trace.py)）。

##### 从追踪中得到计数与 MaxVio

被选中的专家 id 也能给出 token 计数与 MaxVio，无需捕获 logits。要为持有 64 个专家的某个 rank 读取这些值：

```bash
python3 scripts/router_watch.py trace trace/ --num-experts 64 --ranks 0
```

每条 `trace_call` 记录包含一次被捕获调用的 `counts` 与 `maxvio`。`rank_captured_step` 记录在每个层、rank 与 step 内对这些计数求和，再由和计算 MaxVio。这些汇总只覆盖被捕获的 token；global batch 的测量需要其全部原始前向与独立副本，并去除张量并行的重复。拼接多次捕获时，采用“专家计数与 MaxVio”一节的聚合规则。因分配被丢弃而跳过的记录，仍会缺失于这些总计之中。

##### 逐序列均衡

逐序列均衡需要知道每个 token 行属于哪个序列。对于按 `[sequence, batch, hidden]` 排布、完整且未分区的输入，当 batch size 为 B 时，第 `s * B + b` 行属于序列 b。仅当该布局成立时，才向追踪读取器传入 `--sequence-length S --batch-size B`。

在每个序列内部，统计分配给每个专家的次数，包括分配数为零的专家，再由该向量计算 MaxVio。按层汇总这些逐序列数值。

对于打包序列，用实际的序列边界替换定长布局。上下文并行或[序列并行](https://huggingface.co/spaces/nanotron/ultrascale-playbook?section=sequence_parallelism)还需要 token 位置，以便跨 rank 拼接各个片段。要在多次观测之间跟踪同一个 token，还需要它的标识，因为两个训练步中的相同行号通常指向不同的 token。

##### 混合权重

logits 文件支持对施加于被选中专家的权重做近似重建。该 hook 会重新计算这些 logits 并以 bf16 存储。重建权重时，应保留已记录的选择，并使用该次运行的打分函数、归一化与路由缩放因子。

对于 64 个专家、缩放因子为 1 的 softmax 捕获：

```bash
python3 scripts/router_watch.py trace trace/ \
    --num-experts 64 --ranks 0 --score softmax --scale 1
```

若该次运行在选专家之前对全部专家施加了 softmax，则加上 `--pre-softmax`。否则 softmax 作用于被选中的 logits。对 sigmoid 与 sqrt(softplus)，使用该次运行对被选中分数的归一化方式。专家偏置会影响选择；不要把它计入混合权重。

设 w 表示最终选中的权重（含缩放因子），q 为 w 除以其和。先按 token 计算每项指标，再按层汇总：

- <b>最大权重：</b>`max(w)` 是对某个专家输出的最大乘数。比较不同缩放因子下的集中程度时使用 `max(q)`。
- <b>选中权重熵：</b>`-sum(q * log(q))` 的取值范围是 0 到 `log(k)`，随着 k 个被选中权重趋于相等而增大。top-1 时为 0。
- <b>Max1/Max2：</b>最大权重除以次大权重。接近 1 的值表示领先的权重彼此相近；top-1 时该比值无定义。
- <b>估计的混合 RMS：</b>当各专家输出的 RMS 相等且互不相关时，`sqrt(sum(q*q))` 估计的是混合 RMS 相对于单个专家的值（[3.1](#s-3-1)）。使用 w 会包含路由缩放因子。
- <b>Top-k 概率质量：</b>对 pre-softmax 路由，把被选中的完整 softmax 概率在缩放之前求和。原始 sigmoid 与 sqrt(softplus) 分数的解释不同，因为它们不是覆盖全部专家的概率。

举例来说，选中权重 `[0.75, 0.25]` 得到最大权重 0.75、Max1/Max2 为 3，以及约 0.562 的熵（使用自然对数）。

##### 每个 token 到达的节点数

要测量通信扇出，把被选中的专家 id 映射到其目标节点，并统计每个 token 到达的不同节点数。按层报告均值与最大值（[3.7](#s-3-7)）。

向追踪读取器传入 `--node-map nodes.json`。该文件把全局专家 id 映射到节点名，例如 `{"0": "node-a", "1": "node-a", "2": "node-b"}`。对于冗余专家，应捕获调度器实际选择的目标。统计远端节点还需要 token 的源节点，以便将其排除。

把扇出换算为字节数需要隐藏宽度、dtype 与调度器的复制策略：每个专家一份拷贝与每个目标节点一份拷贝会给出不同的通信量。

##### 被丢弃的分配

在设有容量上限时，从路由器的最终路由图中度量丢弃量。对 N 个有效 token 与 K 个保留下来的分配：

Calculation

```text
dropped_fraction = 1 - K / (N * topk)
```

它统计的是丢失的 token-专家分配。一个 token 可能保留其部分专家。计算时应排除被掩码的 token 以及为量化 GEMM 添加的行。这项度量要使用实时 hook，因为保存下来的追踪可能跳过含丢弃的记录。[`ExpertWatch`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-expert_watch_hooks-py) 辅助工具会捕获这张路由图；其配置方式与受支持的设置见“共享与路由贡献”一节。

##### 精度翻转

fp32 翻转率度量的是：当路由器计算改用 fp32 时，被选中的专家集合发生变化的频率。两次计算必须使用同一次前向的输入、权重、偏置与选择规则。比较要以集合为单位，使单纯的顺序变化不计为一次翻转。

对于朴素的 token 选择路由，[`install_fp32_flip_hook`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-router_watch-py) 会在实时状态上完成这一比较。把它挂到所选 MoE 层的路由器上，执行一次 eager 前向。把 `moe_layer`、`model` 和 `tokens` 换成训练 harness 中的对象：

Python

```python
import torch
from scripts.router_watch import install_fp32_flip_hook

previous_tf32 = torch.backends.cuda.matmul.allow_tf32
handle = install_fp32_flip_hook(moe_layer.router, emit=print)
try:
    torch.backends.cuda.matmul.allow_tf32 = False
    output = model(tokens)
finally:
    handle.remove()
    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
```

禁用 TF32 可让作为参考的矩阵乘法获得 fp32 精度。该 hook 在数量有界的一批有效 token 样本上比较被选中的专家集合。其 docstring 列出了受支持的设置；这些设置之外的路由变换会被拒绝。运行时需禁用 CUDA graphs，并避开计时测量的区间。

两次计算都从实时输入的既有精度出发。结果隔离出的是该输入精度下的路由分歧；要评估它对损失的影响，需要另做一个实验（[3.1](#s-3-1)）。

做离线比较时，要保留被捕获前向的确切状态与门控输入，包括抖动。内置的权重转储会在首次观测到调用时给各路由器拍一次快照，因此它不会跟踪此后对权重与均衡偏置的更新。隐藏状态与重算得到的 logits 以 bf16 存储，且快照会省略路由器的线性偏置（若存在）。因此，从这些文件重建出的结果应标注为近似，并说明捕获步骤与缺失的状态。

<a id="s-a-1-expert-activations"></a>

#### 专家激活

##### 捕获激活

加上 `--save run/ --save-activations-interval 100` 即可捕获受支持的线性模块的输入与输出，包括分组专家的 token 计数。每个模块的条目会在其下一次被捕获的调用时被覆盖，最终只保留最后一次捕获的 micro-batch。该 hook 会在被捕获的调用中把张量拷贝到 CPU，因此应使用稀疏的间隔，并配合一次短时间的诊断运行，同时禁用 CUDA graphs 与激活重计算。

##### 各专家输出范数

原生转储中的 `experts.linear_fc2/output0` 含有本地专家的行。按模块的 `input1` token 计数切分这些行，转换为 fp32，再计算每个 token 输出向量的 L2 范数。这些范数的均值刻画该专家的输出幅度。把每个范数除以输出宽度的平方根，得到 token RMS，便于跨宽度比较。

[`expert_watch.py`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-expert_watch-py) 读取脚本会完成这些计算。在装有 PyTorch 的环境中运行：

```bash
python3 scripts/expert_watch.py \
    --unpadded --expert-tp-size 1 activations.pth
```

这些选项会断言被捕获的行不含填充，且专家张量并行度为 1。读取脚本会报告每个专家的 token 数、范数之和与平均范数。它还会报告在收到 token 的专家中，相对中位数的最大与最小平均范数（[3.4](#s-3-4)、[3.6](#s-3-6)）。

空专家没有平均输出范数，因此读取脚本会单独列出空专家。中位数为零时，这些比值同样无定义。把一个专家所有行拼接后取范数，会把输出幅度与 token 数混在一起；对逐 token 范数取平均则使这两项度量保持分离。

这些比值所用的中位数只覆盖单个文件内的专家。要作整层比较，应在计算中位数之前先合并 EP 分片。重复观测可以合并：把每个专家的 `sum_l2` 与 `rows` 分别求和，再相除即得其均值。专家张量并行度大于 1 时，应先合并部分输出向量；各部分的范数无法相加还原出完整向量的范数。这些计算都应排除填充行。

取决于实现中应用的位置，分组 fc2 的输出可能已经包含路由权重。因此，较小的范数可能反映的是较小的路由权重。在各次比较之间保持权重应用的位置不变，并把混合权重与范数一并检查。

对于实时采样，`ExpertWatch` 在其 `routed_experts` 输出中报告同样的逐专家范数统计，包括 `local_max_to_median` 与 `local_min_to_median`。这些比值覆盖本地专家；计算整层中位数之前，应跨 EP rank 合并其统计量。“共享与路由贡献”一节的配置会在同一次前向中收集这些统计。

##### 潜在上投影

要检查潜在上投影，读取 `fc2_latent_proj/output0` 并比较其输入与输出的 RMS（[3.4](#s-3-4)）。RMS 已考虑潜在宽度与模型宽度之间的差异。使用 `--moe-use-norm-before-up-proj` 时，还应在归一化之前采样，以定位增长开始的位置。

##### 共享与路由贡献

要比较这两个分支，需捕获共享输出经过可选 sigmoid 门控之后的结果，以及路由输出经过反置换与合并之后的结果。若存在潜在上投影，也要一并纳入。对每个 token 计算 `norm(shared) / norm(routed)`，并将分母为零的情况单独保留。该比值比较的是两个分支的量级；但两者相加时，向量仍可能相互增强或相互抵消。

原始 fc2 dump 出现得更早：共享 fc2 位于门控之前，路由 fc2 位于合并之前。若要在所需位置取得实时样本，在一次诊断性前向传播周围挂上 [`ExpertWatch`](https://gist.github.com/nmntz/5de952d686f66d7bce5bce8cba9d7139#file-expert_watch_hooks-py)：

Python

```python
from scripts.expert_watch_hooks import ExpertWatch

with ExpertWatch(moe_layer, emit=print):
    output = model(tokens)
```

该辅助工具支持 eager 执行配合全对全通信调度器、张量并行与专家张量并行规模均为 1，且共享专家重叠处于禁用状态。样本必须未经 padding，量化与专家 padding 也须禁用。如上述示例所示，将 hook 的作用范围限制在诊断性前向传播内，并按 rank 保存 JSON 输出，同时记录 step 与 micro-batch 标识。

对于标准 MoE，该辅助工具从总输出中减去门控后的共享输出，从而还原路由分支。这一减法会保留原始加法带来的舍入误差，因此当路由分支的贡献相对共享分支很小时，应在相加之前直接捕获。对于潜在 MoE，该辅助工具直接捕获上投影的输出。分支汇总包含 padding 位置，因此这一比较要求使用未经 padding 的样本。

要在挂载之前先在 CPU 上验证这些 hook，运行 `python -m unittest scripts.test_router_watch scripts.test_expert_watch`。

<a id="s-a-1-run-health"></a>

#### 运行健康状况

##### 损失与梯度信号

把 LM 损失与梯度范数和路由器、专家相关的测量放在一起看。以下 flag 会增加运行级信号：

- `--log-throughput`：训练吞吐量。
- `--log-params-norm`：参数范数。
- `--log-num-zeros-in-grad`：模型梯度中零元素的个数。
- `--log-max-attention-logit`：最大的注意力 logit；需要 [Transformer Engine](https://github.com/NVIDIA/TransformerEngine) 2.9 或更高版本。

要排查特定专家上的下溢（[3.7](#s-3-7)），在梯度累加之后、优化器更新之前统计专家权重梯度中精确为零的元素。将这一按专家统计的计数与相同配置的 BF16 运行结果对比。

NaN 检查默认启用。检测到 NaN 会中止当前 step 并触发重跑处理（[3.6](#s-3-6)）；`--no-check-for-nan-in-loss-and-grad` 可禁用该检查。

##### 计时与显存

加上 `--timing-log-level 2 --timing-log-option all` 可获得各 rank 的前向与反向耗时。按流水线阶段对 rank 分组，以定位较慢的阶段，包括承载 MTP 的阶段（[3.6](#s-3-6)）。随后用 [3.7](#s-3-7) 中的工具对该阶段做性能分析。

比较各次运行中同一个预热之后的区间。对于峰值显存，在该区间开始时重置 CUDA 峰值统计，并在区间结束时于每个 rank 上读取 `torch.cuda.max_memory_allocated()`。对各 rank 取最大值，即为所报告的最高峰值已分配显存。

<a id="s-a-2"></a>

### A.2 调试索引

第 3 章是逐项展开的：从一个 flag 讲到它对这次运行做了什么。当运行出现异常时，你要反过来走：先在仪表盘上看到某个症状，再去找它背后的配置。本附录就是那张反向索引，一个症状一行，每行指回正文中解释该症状的相应部分。

不过在归咎于某个设置之前，先用 [2.5](#s-2-5) 末尾的两项检查排除技术栈本身的问题。

<a id="s-a-2-read-the-index"></a>

#### 阅读索引

每一行给出一个标签、症状及最先变化的信号，以及应阅读的章节。标签按失败方式对运行分类：`slow`、`OOM`、`blows up`、`learns badly`，以及用于在首次迭代之前就停止的运行的 `won't start`。先找到你的标签，再看最先变化的信号，该行会告诉你该往哪里走；引言中的图绘制了除 `global_aux_loss` 设置之外的所有这些行，这一设置没有可供入手的信号。

<details>
<summary>调试索引：42 种症状</summary>

| 标签 | 症状 | 参阅 |
| --- | --- | --- |
| `slow` | 吞吐量下降 | [3.3](#s-3-3)、[3.7](#s-3-7) 性能分析 |
| `slow` | 单节点 step 有一半时间耗在全对全通信上 | [3.3](#s-3-3) 先做均衡，再做 [3.7](#s-3-7) 的重叠 |
| `slow` | 辅助损失接近 1，但有一块 GPU 很慢 | [3.3 不均衡的代价](#s-3-3-cost-of-imbalance)（路由器概率平坦时，无论负载如何，辅助损失都等于 1；应看 MaxVio） |
| `slow`, `learns badly` | 无损失偏置训练在跑了很多步之后仍不均衡 | [3.3 无损失偏置](#s-3-3-loss-free-bias)（固定步长存在滞后；分位数均衡） |
| `slow`, `learns badly` | 少数专家只在最前面几层过载 | [3.2](#s-3-2) 哈希层，[3.5 稠密层](#s-3-5-dense-layers) |
| `slow` | 每个 token 的全对全通信都要到达所有节点 | [3.7 互连](#s-3-7-interconnect) 与分组受限路由 |
| `slow` | 改用数量更多、规模更小的专家后吞吐量下降 | [3.4](#s-3-4) 数量与规模 |
| `slow`, `OOM` | 开启 MTP 后 step 明显变慢，或在流水线并行下增加层数时 OOM | [3.6 MTP](#s-3-6-mtp) |
| `slow` | 全对全通信在性能分析中完全暴露 | [3.5 模块连接](#s-3-5-block-wiring)、[3.7 重叠](#s-3-7-overlap) |
| `slow` | 在我们的 EP16 代理上多节点慢约 25 倍，且 NCCL 日志显示“Using network Socket” | [3.7 互连](#s-3-7-interconnect) |
| `slow` | 换成 `global_aux_loss` 后 step 变慢 | [3.3 作用域](#s-3-3-scope) |
| `slow` | 在分位数均衡下，每个全局 batch 的 MaxVio 很低，但每个 micro-batch 的 MaxVio 很高 | [3.3 分位数](#s-3-3-quantile) |
| `slow` | 使用 `--moe-latent-size` 时 step 变慢 | [3.4 潜在 MoE](#s-3-4-latent-moe)，源于两个 d × ℓ 投影和更小的专家 GEMM（[3.4](#s-3-4)）；LatentMoE 报告的吞吐量属于推理服务场景，并发为 1 时低 12% |
| `slow` | 在路由 top-k 之上增加共享专家后推理变慢 | [3.4 共享专家](#s-3-4-shared-experts) |
| `slow` | 全量重计算仍然开着 | [3.7 显存](#s-3-7-memory) |
| `slow` | 在均衡、重叠与算子融合之后 TFLOP/s 仍不达标 | [3.7 精度](#s-3-7-precision) |
| `OOM` | 单个 rank 上 OOM | [3.3](#s-3-3)（不均衡），[3.7](#s-3-7) 显存 |
| `OOM` | 峰值显存看起来正常，但有一个 rank OOM | [3.7](#s-3-7) 显存（Megatron 只记录数据并行 rank 0） |
| `blows up` | 出现 NaN，而其之前没有任何指标变化（梯度范数、参数范数、z-loss 平稳） | [3.6](#s-3-6) 稳定性（没有告警；换一块 GPU 重跑可区分故障 GPU 与可复现的 NaN） |
| `blows up` | 同一个节点上两次出现退出码 16 | [3.6](#s-3-6) 稳定性（重跑需要换一块 GPU） |
| `blows up` | Muon 训练在最初几步就发散 | [3.6](#s-3-6) 优化器（更新缩放，`--muon-extra-scale-factor`） |
| `blows up` | 尖峰之前 z-loss 或路由器 logits 持续上升 | [3.1](#s-3-1) 精度（若 NaN 之前 z-loss 平稳，则应指向 [3.6](#s-3-6) 稳定性） |
| `blows up` | 专家输出范数增大，或其最大值与中位数之比在尖峰前上升 | [3.4](#s-3-4) 激活（截断） |
| `blows up` | 使用潜在 MoE 时激活爆炸或出现尖峰 | [3.4](#s-3-4) 潜在 MoE（上投影之前的范数） |
| `blows up` | 梯度范数和负载均衡损失在 NaN 前几个迭代出现跳变 | [3.6](#s-3-6) 稳定性，[3.3](#s-3-3)。我们的 7B-A1B |
| `blows up` | Muon 下出现损失尖峰，而从附近的检查点恢复训练通常可以避免 | [3.6](#s-3-6) 优化器（bf16 下的正交化） |
| `learns badly` | RL 奖励停滞或崩溃，同时训练与推理的概率差不断扩大 | 4 RL 路由 |
| `learns badly` | 损失平稳，但 MaxVio 或某个专家的输出范数偏离层内中位数（坍缩、死亡专家或异常专家） | [3.6](#s-3-6) 稳定性，[3.3](#s-3-3) |
| `learns badly` | top-k 权重全部相等（门控平坦） | [3.1](#s-3-1) 锐度 |
| `learns badly` | 开启辅助损失时仍有死亡专家 | [3.3 辅助损失](#s-3-3-aux-loss)（系数太小） |
| `learns badly` | `global_aux_loss` 在每个全局 batch 的 micro-batch 超过 256 时 | [3.3 作用域](#s-3-3-scope) Flags（bf16 计数器） |
| `learns badly`, `blows up` | 最初几个 MoE 层出现路由坍缩或发散 | [3.5 稠密层](#s-3-5-dense-layers) |
| `learns badly` | 设置了容量因子，损失落后于不丢弃训练 | [3.7 容量与副本](#s-3-7-capacity-and-replicas)（丢弃不会被记录 |
| `learns badly` | Muon 下专家逐层坍缩 | [3.6](#s-3-6) 优化器 |
| `learns badly` | 使用 `--moe-router-pre-softmax`（top-k 权重未重归一化）时，损失高于重归一化的训练 | [3.1 输出缩放](#s-3-1-output-scale) |
| `learns badly` | 专家未按领域特化 | [3.3 作用域](#s-3-3-scope) |
| `learns badly` | LM 损失随辅助系数上升 | [3.3 辅助损失](#s-3-3-aux-loss) |
| `learns badly` | 专家变小时损失不再改善 | [3.4 数量与规模](#s-3-4-count-and-size) |
| `learns badly` | 用专家选择路由训练的模型在推理时表现不同 | [3.2 由谁选择](#s-3-2-who-selects) |
| `learns badly` | upcycling 得到的 MoE 在初期优势之后学得很慢 | [3.6 Upcycling](#s-3-6-upcycling) |
| `won't start` | `--moe-use-upcycling` 报错“unexpected keyword argument 'model'”，或缺少 `pre_mlp_layernorm` 键 | [3.6](#s-3-6) upcycling（两个上游 bug） |
| `won't start` | 开启 `--overlap-moe-expert-parallel-comm` 后出现关于全量重计算的 assert | [3.7](#s-3-7) 重叠与显存 |

</details>

信号比症状更重要，因为同一症状的成因可能位于不同部分。在我们遇到的每次 NaN 之前，我们关注的信号（梯度范数、参数范数或 z-loss）都保持平稳，而我们追踪到的那一个信号诞生于分组专家 GEMM 的反向传播。对于这类 NaN，Megatron 在另一块 GPU 上重跑，可以区分是 GPU 故障，还是数据或模型本身产生的 NaN（[3.6 稳定性](#s-3-6-stability)）。辅助损失接近 1 的慢 step 则应转而看 MaxVio：[Megatron](https://github.com/NVIDIA/Megatron-LM) 的辅助损失 [等于 1](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L147-L150)：只要路由器概率平坦，无论负载如何，单块过载的 GPU 都能藏在它后面（[3.3 不均衡的代价](#s-3-3-cost-of-imbalance)）。

## 引用

学术场景中请按以下格式引用本作品：

```text
Nouamane Tazi, Leandro von Werra, Thomas Wolf (2026). "The Ultimate MoE Training Handbook".
```

BibTeX 引用

```bibtex
@misc{tazi2026_the_ultimate_moe_training_handbook,
  title={The Ultimate MoE Training Handbook},
  author={Nouamane Tazi and Leandro von Werra and Thomas Wolf},
  year={2026},

}
```

## 使用许可

本译文基于 Hugging Face 的 [The Ultimate MoE Training Handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) 翻译，原作者 Nouamane Tazi、Leandro von Werra、Thomas Wolf，原文采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可。译文由 [leonyuhe](https://github.com/leonyuhe) 维护，非 Hugging Face 官方中文版。

中文译文也以 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 许可发布。[中文译本署名与许可说明](https://github.com/leonyuhe/moe-handbook-zh/blob/f4ce1efe9501478ceef5e7c9811dd1208bbaca8a/NOTICE)。

<a id="references"></a>

## 参考文献

- <a id="ref-2605.27605"></a> Julien Abadji, Marah Abdin, Connor Adams, Eric Alcaide, Mustafa Altun et al. (2026). [Laguna M.1/XS.2 Technical Report](https://arxiv.org/abs/2605.27605). arXiv:2605.27605.
- <a id="ref-2604.12163"></a> Chandan Akiti, Ajay Modukuri, Murali Nandan Nagarapu, Gunavardhan Akiti, Haozhe Liu (2026). [Nucleus-Image: Sparse MoE for Image Generation](https://arxiv.org/abs/2604.12163). arXiv:2604.12163.
- <a id="ref-2404.05019"></a> Weilin Cai, Juyong Jiang, Le Qin, Junwei Cui, Sunghun Kim et al. (2024). [Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts](https://arxiv.org/abs/2404.05019). arXiv:2404.05019.
- <a id="ref-doc-4"></a> Jonathan Chang. [Causal Routing Bias for Aux-Loss-Free MoE Training](https://jonathanc.net/blog/causal-routing-bias). blog.
- <a id="ref-2605.27358"></a> Yanbei Chen, Hanxian Huang, Ernie Chang, Jacob Szwejbka, Digant Desai et al. (2026). [MobileMoE: Scaling On-Device Mixture of Experts](https://arxiv.org/abs/2605.27358). arXiv:2605.27358.
- <a id="ref-2609.04575"></a> Xing Chen, Hengshuai Yao (2026). [Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575). arXiv:2609.04575.
- <a id="ref-2204.09179"></a> Zewen Chi, Li Dong, Shaohan Huang, Damai Dai, Shuming Ma et al. (2022). [On the Representation Collapse of Sparse Mixture of Experts](https://arxiv.org/abs/2204.09179). arXiv:2204.09179.
- <a id="ref-2202.01169"></a> Aidan Clark, Diego de las Casas, Aurelia Guy, Arthur Mensch, Michela Paganini et al. (2022). [Unified Scaling Laws for Routed Language Models](https://arxiv.org/abs/2202.01169). arXiv:2202.01169.
- <a id="ref-2602.04870"></a> Chenwei Cui, Rockwell Jackson, Benjamin Joseph Herrera, Ana María Tárano, Hannah Kerner (2026). [Multi-Head LatentMoE and Head Parallel: Communication-Efficient and Deterministic MoE Parallelism](https://arxiv.org/abs/2602.04870). arXiv:2602.04870.
- <a id="ref-2401.06066"></a> Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao et al. (2024). [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066). arXiv:2401.06066.
- <a id="ref-doc-1"></a> DeepSeek-AI. [DeepSeek V4.1 Flash 大规模推理部署实践 (the DeepInfer release post)](https://zhuanlan.zhihu.com/p/2095560295930508953). Zhihu.
- <a id="ref-doc-2"></a> DeepSeek-AI. [DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md). GitHub, deepseek-ai/DeepInfer.
- <a id="ref-doc-3"></a> DeepSeek-AI. [DeepInfer](https://github.com/deepseek-ai/DeepInfer). GitHub.
- <a id="ref-2405.04434"></a> DeepSeek-AI, Aixin Liu, Bei Feng, Bin Wang, Bingxuan Wang et al. (2024). [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434). arXiv:2405.04434.
- <a id="ref-2412.19437"></a> DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang et al. (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437.
- <a id="ref-2606.19348"></a> DeepSeek-AI, Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang et al. (2026). [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348). arXiv:2606.19348.
- <a id="ref-2609.19969"></a> DeepSeek-AI, Anyi Xu, B. Li, Bangcai Lin, Bing Xue et al. (2026). [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969). arXiv:2609.19969.
- <a id="ref-2511.11505"></a> Yonatan Dukler, Guihong Li, Deval Shah, Jiang Liu, Vikram Appia et al. (2025). [FarSkip-Collective: Unhobbling Blocking Communication in Mixture of Experts Models](https://arxiv.org/abs/2511.11505). arXiv:2511.11505.
- <a id="ref-2601.18089"></a> Venmugil Elango, Nidhi Bhatia, Roger Waleffe, Rasoul Shafipour, Tomer Asida et al. (2026). [LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089). arXiv:2601.18089.
- <a id="ref-doc-0"></a> Hugging Face (2025). [The Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/).
- <a id="ref-2101.03961"></a> William Fedus, Barret Zoph, Noam Shazeer (2021). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961). arXiv:2101.03961.
- <a id="ref-2211.15841"></a> Trevor Gale, Deepak Narayanan, Cliff Young, Matei Zaharia (2022). [MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/abs/2211.15841). arXiv:2211.15841.
- <a id="ref-2602.15763"></a> GLM-5-Team, Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du et al. (2026). [GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763). arXiv:2602.15763.
- <a id="ref-2509.21892"></a> Naibin Gu, Zhenyu Zhang, Yuchen Feng, Yilong Chen, Peng Fu et al. (2025). [Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts](https://arxiv.org/abs/2509.21892). arXiv:2509.21892.
- <a id="ref-2609.13058"></a> Hongyi He, Zhenghao Lin, Xiao Liu, Peng Cheng, Yan Lu et al. (2026). [Expert-Space Exploration in MoE Reinforcement Learning](https://arxiv.org/abs/2609.13058). arXiv:2609.13058.
- <a id="ref-2203.15556"></a> Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). arXiv:2203.15556.
- <a id="ref-2512.16248"></a> Qingguo Hu, Zhenghao Lin, Ziyue Yang, Yucheng Ding, Xiao Liu et al. (2025). [Sigma-MoE-Tiny Technical Report](https://arxiv.org/abs/2512.16248). arXiv:2512.16248.
- <a id="ref-2602.10604"></a> Ailin Huang, Ang Li, Aobo Kong, Bin Wang, Binxing Jiao et al. (2026). [Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604). arXiv:2602.10604.
- <a id="ref-2605.25704"></a> Peijie Jiang, Yuqi Feng, Cunyin Peng, Qian Zhao, Jia Liu et al. (2026). [PowLU: An Activation Function for Stable Pre-Training of LLMs](https://arxiv.org/abs/2605.25704). arXiv:2605.25704.
- <a id="ref-2609.39137"></a> Peng Jin, Zihan Qiu, Zekun Wang, Bo Zheng, Yang Xu et al. (2026). [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control](https://arxiv.org/abs/2609.39137). arXiv:2609.39137.
- <a id="ref-2605.31268"></a> Marko Kojic, Ivan Bondyrev, Aral de Moor, Joseph Shtok, Petr Borovlev et al. (2026). [Mellum2 Technical Report](https://arxiv.org/abs/2605.31268). arXiv:2605.31268.
- <a id="ref-2212.05055"></a> Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp, Carlos Riquelme Ruiz, Basil Mustafa et al. (2022). [Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055). arXiv:2212.05055.
- <a id="ref-2506.02890"></a> Jakub Krajewski, Marcin Chochowski, Daniel Korzekwa (2025). [Scaling Fine-Grained MoE Beyond 50B Parameters: Empirical Evaluation and Practical Insights](https://arxiv.org/abs/2506.02890). arXiv:2506.02890.
- <a id="ref-doc-12"></a> AWS Labs. [awsome-distributed-ai, NCCL test recipes](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/nccl-tests). GitHub.
- <a id="ref-2605.18106"></a> Tim Tsz-Kit Lau, Weijie Su (2026). [Symmetry-Compatible Principle for Optimizer Design: Embeddings, LM Heads, SwiGLU MLPs, and MoE Routers](https://arxiv.org/abs/2605.18106). arXiv:2605.18106.
- <a id="ref-2605.11689"></a> Margaret Li, Sneha Kudugunta, Danielle Rothermel, Luke Zettlemoyer (2026). [Slicing and Dicing: Configuring Optimal Mixtures of Experts](https://arxiv.org/abs/2605.11689). arXiv:2605.11689.
- <a id="ref-2601.08215"></a> Seng Pei Liew, Kenta Shinzato, Yuyang Dong (2026). [Towards Principled Design of Mixture-of-Experts Language Models under Memory and Inference Constraints](https://arxiv.org/abs/2601.08215). arXiv:2601.08215.
- <a id="ref-2608.09119"></a> Junghwan Lim, Joon Son Chung, Sungmin Lee, Wai Ting Cheung, Gihun Cho et al. (2026). [Motif 3: Technical Report](https://arxiv.org/abs/2608.09119). arXiv:2608.09119.
- <a id="ref-2502.16982"></a> Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai et al. (2025). [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982). arXiv:2502.16982.
- <a id="ref-2609.00791"></a> Jiang Liu, Sudhanshu Ranjan, Prakamya Mishra, Yonatan Dukler, Gowtham Ramesh et al. (2026). [Instella-MoE Technical Report](https://arxiv.org/abs/2609.00791). arXiv:2609.00791.
- <a id="ref-2510.11370"></a> Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang et al. (2025). [Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370). arXiv:2510.11370.
- <a id="ref-2409.02060"></a> Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Jacob Morrison et al. (2024). [OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060). arXiv:2409.02060.
- <a id="ref-2609.28053"></a> Pit Neitemeier, Jiaze Li, Alessio Serra, Philipp Scholl, Sohir Maskey (2026). [Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts](https://arxiv.org/abs/2609.28053). arXiv:2609.28053.
- <a id="ref-doc-10"></a> NVIDIA. [enroot](https://github.com/NVIDIA/enroot). GitHub.
- <a id="ref-doc-11"></a> NVIDIA. [nccl-tests](https://github.com/NVIDIA/nccl-tests). GitHub.
- <a id="ref-doc-6"></a> NVIDIA. [Megatron-LM PR #1913, feat(moe): Fine-grained activation offloading](https://github.com/NVIDIA/Megatron-LM/pull/1913). GitHub.
- <a id="ref-doc-7"></a> NVIDIA. [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html). DCGM documentation.
- <a id="ref-doc-9"></a> NVIDIA. [pyxis](https://github.com/NVIDIA/pyxis). GitHub.
- <a id="ref-2509.25149"></a> NVIDIA, Felix Abecassis, Anjulie Agrusa, Dong Ahn, Jonah Alben et al. (2025). [Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149). arXiv:2509.25149.
- <a id="ref-2604.12374"></a> NVIDIA, Aakshita Chandiramani, Aaron Blakeman, Abdullahi Olaoye, Abhibha Gupta et al. (2026). [Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2604.12374). arXiv:2604.12374.
- <a id="ref-2606.15007"></a> NVIDIA, Aaron Blakeman, Aaron Thomas, Aastha Jhunjhunwala, Abhibha Gupta et al. (2026). [Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2606.15007). arXiv:2606.15007.
- <a id="ref-2508.10925"></a> OpenAI, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman et al. (2025). [gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925). arXiv:2508.10925.
- <a id="ref-2601.07022"></a> Sungrae Park, Sanghoon Kim, Jungho Cho, Gyoungjin Gim, Dawoon Jung et al. (2026). [Solar Open Technical Report](https://arxiv.org/abs/2601.07022). arXiv:2601.07022.
- <a id="ref-2501.11873"></a> Zihan Qiu, Zeyu Huang, Bo Zheng, Kaiyue Wen, Zekun Wang et al. (2025). [Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873). arXiv:2501.11873.
- <a id="ref-2608.04502"></a> Chengyu Qiu, Xiao Fu, Fengcun Li, Yulei Qian, Yuchen Xie et al. (2026). [AFD-Ledger: Deployment Provisioning for Attention--FFN Disaggregation](https://arxiv.org/abs/2608.04502). arXiv:2608.04502.
- <a id="ref-2608.30320"></a> Zihan Qiu, Zekun Wang, Xiao Li, Yanpeng Li, Yang Xu et al. (2026). [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320). arXiv:2608.30320.
- <a id="ref-2106.04426"></a> Stephen Roller, Sainbayar Sukhbaatar, Arthur Szlam, Jason Weston (2021). [Hash Layers For Large Sparse Models](https://arxiv.org/abs/2106.04426). arXiv:2106.04426.
- <a id="ref-2608.10605"></a> Soumajyoti Sarkar, Yuxin Tang, Sheng Zha (2026). [Compute-Optimal Is Not Cluster-Optimal: Systems-Aware Scaling for Sparse Mixture-of-Experts](https://arxiv.org/abs/2608.10605). arXiv:2608.10605.
- <a id="ref-1701.06538"></a> Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le et al. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538). arXiv:1701.06538.
- <a id="ref-doc-8"></a> StepFun. [Inside Step 5 Preview](https://platform.stepfun.ai/blog/inside-step-5-preview). blog.
- <a id="ref-2507.19427"></a> StepFun, Bin Wang, Bojun Wang, Changyi Wan, Guanzhe Huang et al. (2025). [Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427). arXiv:2507.19427.
- <a id="ref-2409.12210"></a> Manxi Sun, Wei Liu, Jian Luan, Pengzhi Gao, Bin Wang (2024). [Mixture of Diverse Size Experts](https://arxiv.org/abs/2409.12210). arXiv:2409.12210.
- <a id="ref-2603.11535"></a> Hanchi Sun, Yixin Liu, Yonghui Wu, Lichao Sun (2026). [Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing](https://arxiv.org/abs/2603.11535). arXiv:2603.11535.
- <a id="ref-2505.04519"></a> Yehui Tang, Yichun Yin, Yaoyuan Wang, Hang Zhou, Yu Pan et al. (2025). [Pangu Ultra MoE: How to Train Your Big MoE on Ascend NPUs](https://arxiv.org/abs/2505.04519). arXiv:2505.04519.
- <a id="ref-2505.21411"></a> Yehui Tang, Xiaosong Li, Fangcheng Liu, Wei Guo, Hang Zhou et al. (2025). [Pangu Pro MoE: Mixture of Grouped Experts for Efficient Sparsity](https://arxiv.org/abs/2505.21411). arXiv:2505.21411.
- <a id="ref-doc-5"></a> Kimi Team. [Kimi K3 tech report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf). GitHub, MoonshotAI/Kimi-K3.
- <a id="ref-2509.01322"></a> Meituan LongCat Team, Bayan, Bei Li, Bingye Lei, Bo Wang et al. (2025). [LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322). arXiv:2509.01322.
- <a id="ref-2510.22115"></a> Ling Team, Ang Li, Ben Liu, Binbin Hu, Bing Li et al. (2025). [Every Activation Boosted: Scaling General Reasoner to 1 Trillion Open Language Foundation](https://arxiv.org/abs/2510.22115). arXiv:2510.22115.
- <a id="ref-2607.24653"></a> Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, M. C. et al. (2026). [Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653). arXiv:2607.24653.
- <a id="ref-2610.11959"></a> Xiaomi LLM-Core Team, Zongming Qiao, Ziyue Hua, Zirui Ou, Zihao Yue et al. (2026). [MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959). arXiv:2610.11959.
- <a id="ref-2507.17702"></a> Changxin Tian, Kunlong Chen, Jia Liu, Ziqi Liu, Zhiqiang Zhang et al. (2025). [Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models](https://arxiv.org/abs/2507.17702). arXiv:2507.17702.
- <a id="ref-2412.09952"></a> Aditya Vavre, Ethan He, Dennis Liu, Zijie Yan, June Yang et al. (2024). [Llama 3 Meets MoE: Efficient Upcycling](https://arxiv.org/abs/2412.09952). arXiv:2412.09952.
- <a id="ref-2408.10681"></a> An Wang, Xingwu Sun, Ruobing Xie, Shuaipeng Li, Jiaqi Zhu et al. (2024). [HMoE: Heterogeneous Mixture of Experts for Language Modeling](https://arxiv.org/abs/2408.10681). arXiv:2408.10681.
- <a id="ref-2408.15664"></a> Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai (2024). [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664). arXiv:2408.15664.
- <a id="ref-2602.04705"></a> Haifeng Wang, Hua Wu, Tian Wu, Yu Sun, Jing Liu et al. (2026). [ERNIE 5.0 Technical Report](https://arxiv.org/abs/2602.04705). arXiv:2602.04705.
- <a id="ref-2406.06563"></a> Tianwen Wei, Bo Zhu, Liang Zhao, Cheng Cheng, Biye Li et al. (2024). [Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models](https://arxiv.org/abs/2406.06563). arXiv:2406.06563.
- <a id="ref-2508.07785"></a> Haoyuan Wu, Haoxing Chen, Xiaodong Chen, Zhanchao Zhou, Tieyuan Chen et al. (2025). [Grove MoE: Towards Efficient and Superior MoE LLMs with Adjugate Experts](https://arxiv.org/abs/2508.07785). arXiv:2508.07785.
- <a id="ref-2608.27874"></a> Weicheng Xue, Bingqiang Wang, Li Yuan, Huihui Zhou, Yonghong Tian (2026). [TerraceMoE: A Cost Model for Hierarchical MoE All-to-All Communication](https://arxiv.org/abs/2608.27874). arXiv:2608.27874.
- <a id="ref-2603.07685"></a> Zijie Yan, Hongxiao Bai, Xin Yao, Dennis Liu, Tong Liu et al. (2026). [Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685). arXiv:2603.07685.
- <a id="ref-2505.09388"></a> An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui et al. (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388.
- <a id="ref-2601.14327"></a> YuanLab.ai, Shawn Wu, Jiangang Luo, Darcy Chen, Sean Wang et al. (2026). [Yuan3.0 Ultra: A Trillion-Parameter Enterprise-Oriented MoE LLM](https://arxiv.org/abs/2601.14327). arXiv:2601.14327.
- <a id="ref-2603.02731"></a> Wuyue Zhang, Chongdong Huang, Chunbo You, Cheng Gu, Fengjuan Wang et al. (2026). [Practical FP4 Training for Large-Scale MoE Models on Hopper GPUs](https://arxiv.org/abs/2603.02731). arXiv:2603.02731.
- <a id="ref-2507.18071"></a> Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu et al. (2025). [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071). arXiv:2507.18071.
- <a id="ref-2512.01374"></a> Chujie Zheng, Kai Dang, Bowen Yu, Mingze Li, Huiqiang Jiang et al. (2025). [Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374). arXiv:2512.01374.
- <a id="ref-2202.09368"></a> Yanqi Zhou, Tao Lei, Hanxiao Liu, Nan Du, Yanping Huang et al. (2022). [Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368). arXiv:2202.09368.
- <a id="ref-2504.02263"></a> Ruidong Zhu, Ziheng Jiang, Chao Jin, Peng Wu, Cesar A. Stuardo et al. (2025). [MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263). arXiv:2504.02263.
- <a id="ref-2607.15810"></a> Zhengyang Zhuge, Hao Yu, Xin Wang, Zheng Li, Yizhong Cao et al. (2026). [QUADS: Stabilizing NVFP4 Reinforcement Learning for MoE via QUantization-error Alignment across Dual Sides](https://arxiv.org/abs/2607.15810). arXiv:2607.15810.
- <a id="ref-2411.03884"></a> Zhijian Zhuo, Ya Wang, Yutao Zeng, Xiaoqing Li, Xun Zhou et al. (2024). [Polynomial Composition Activations: Unleashing the Dynamics of Large Language Models](https://arxiv.org/abs/2411.03884). arXiv:2411.03884.
- <a id="ref-2202.08906"></a> Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang et al. (2022). [ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906). arXiv:2202.08906.

### 代码、配置与数据

- <a id="ref-src-cfg-moe-every"></a> An MoE in every layer, [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json).
- <a id="ref-src-trinity-centered"></a> Arcee AI, 2026, <em>Arcee Trinity Large Technical Report</em>, arXiv:2602.17004, §2.3.
- <a id="ref-src-aa-open-top"></a> Artificial Analysis Intelligence Index v5.0.1, [open-weights models](https://artificialanalysis.ai/models/open-source).
- <a id="ref-src-engram-s23"></a> Cheng et al., 2026, <em>Conditional Memory via Scalable Lookup</em>, arXiv:2601.07372, §2.2 (suffix N-grams of canonical token ids, retrieved by hashing into embedding tables) and §2.3.
- <a id="ref-src-lexi-gate"></a> Chitty-Venkata, Madireddy, Emani and Vishwanath, 2025, <em>LExI: Layer-Adaptive Active Experts for Efficient MoE Model Inference</em>, arXiv:2509.02753.
- <a id="ref-src-parallel-block"></a> [`CohereLabs/North-Mini-Code-1.0`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/d11e61a842617a22dc328552fa5bb86231ee4f37/config.json).
- <a id="ref-src-datatrove-skip"></a> datatrove, `src/datatrove/executor/base.py` [L30](https://github.com/huggingface/datatrove/blob/2c895af7a95010a96fa53e2dc77cc0ce92799e3f/src/datatrove/executor/base.py#L30).
- <a id="ref-src-v32-keep-routing"></a> DeepSeek-AI, 2025, <em>DeepSeek-V3.2</em>, arXiv:2512.02556.
- <a id="ref-src-deepep-readme"></a> DeepSeek-AI, DeepEP README at tag v1.2.1.
- <a id="ref-src-cfg-dsv3"></a> DeepSeek-V3 [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json).
- <a id="ref-src-cfg-v4flash-rs"></a> DeepSeek-V4-Flash [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json).
- <a id="ref-src-dsv4-gate-code"></a> DeepSeek-V4-Pro Hub `inference/model.py`, `Gate` ([L546](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L546)).
- <a id="ref-src-hub-dsv4pro-route"></a> DeepSeek-V4-Pro's own inference code, [`model.py#L556`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L556) (hash routing when `layer_id < n_hash_layers`).
- <a id="ref-src-hub-v41-engram"></a> DeepSeek-V4.1-Flash on the Hub (rev 314113f), [`inference/engram.py#L90`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L90).
- <a id="ref-src-hub-dsv41"></a> DeepSeek-V4.1-Flash's own inference code, [`model.py#L811`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/2cba9e42aa026125f3ed06c6d98c1db82f7ca027/inference/model.py#L811) (router GEMM in fp32, divided by `gate_temp`, 1.0 by default).
- <a id="ref-src-emo-init"></a> EMO, 2026, arXiv:2605.13247, §3.3.
- <a id="ref-src-expup-copy"></a> Expert Upcycling, 2026, arXiv:2604.19835, Definition 3.1.
- <a id="ref-src-expup-drop"></a> Expert Upcycling, arXiv:2604.19835, App. D, Tables 9 and 11.
- <a id="ref-src-shape-glm53"></a> GLM-5.3 publisher [`config.json`](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json).
- <a id="ref-src-grok2-parallel"></a> Grok 2, [`config.json`](https://huggingface.co/xai-org/grok-2/blob/main/config.json).
- <a id="ref-src-grok2-softcap"></a> Grok 2, [`config.json`](https://huggingface.co/xai-org/grok-2/blob/daf4395a80ad177386cfe39641b64fc12b1d70ed/config.json).
- <a id="ref-src-hf-jobs-hardware"></a> `hf jobs hardware`.
- <a id="ref-src-cfg-swiglu"></a> `hidden_act: silu` with gated experts in [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json).
- <a id="ref-src-lowbit-all-cfg"></a> Hub config.json `quantization_config`, [`Qwen/Qwen3-30B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/blob/9b534e4318b7ebc3c961a839f13eb18b1833f441/config.json).
- <a id="ref-src-lowbit-experts-cfg"></a> Hub config.json `quantization_config`, [`Zyphra/ZAYA1-8B-MXFP4-Experts`](https://huggingface.co/Zyphra/ZAYA1-8B-MXFP4-Experts/blob/d8602cda89e0f5f8ff268593778f4f27c8cbfe65/config.json).
- <a id="ref-src-hub-gated"></a> Hugging Face Hub API, [`api/models/meta-llama/Llama-3.2-1B`](https://huggingface.co/api/models/meta-llama/Llama-3.2-1B).
- <a id="ref-src-hf-jobs-pricing"></a> Hugging Face, [Jobs, Pricing and Billing](https://huggingface.co/docs/hub/jobs-pricing).
- <a id="ref-src-hf-jobs-guide"></a> Hugging Face, [Run and manage Jobs](https://huggingface.co/docs/huggingface_hub/en/guides/jobs).
- <a id="ref-src-interns1pro-s21"></a> Intern-S1-Pro, 2026, <em>Intern-S1-Pro: Scientific Multimodal Foundation Model at Trillion Scale</em>, arXiv:2603.25040, §2.1 Group Routing.
- <a id="ref-src-cfg-k3"></a> Kimi K3 [`config.json`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json).
- <a id="ref-src-hub-kimi-k3"></a> Kimi K3's repo code, [`modeling_kimi_linear.py#L707-L712`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L707-L712) (router GEMM in fp32, sigmoid).
- <a id="ref-src-hub-kimi-k3-route"></a> Kimi K3's repo code, [`modeling_kimi_linear.py#L724`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L724).
- <a id="ref-src-k25-mask"></a> Kimi Team, 2026, <em>Kimi K2.5: Visual Agentic Intelligence</em>, arXiv:2602.02276.
- <a id="ref-src-kimivl-bias"></a> Kimi-VL-A3B-Instruct publisher [`config.json`](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/main/config.json).
- <a id="ref-src-kexaone-peak"></a> LG AI Research, 2026, <em>K-EXAONE 2.0 Technical Report</em>, arXiv:2608.04505, §2.2 Training stability.
- <a id="ref-src-kexaone-grow"></a> LG AI Research, 2026, <em>K-EXAONE 2.0 Technical Report</em>, arXiv:2608.04505, §2.2.
- <a id="ref-src-longcat-ngram-f2"></a> Liu et al. (Meituan LongCat), 2026, <em>Scaling Embeddings Outperforms Scaling Experts in Language Models</em>, arXiv:2601.21204, Fig. 2 and §3.2.1, 280M active parameters, 300B tokens.
- <a id="ref-src-flashlite-ngram"></a> Liu et al. (Meituan LongCat), 2026, <em>Scaling Embeddings Outperforms Scaling Experts in Language Models</em>, arXiv:2601.21204, §6, [`config.json`](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/b62b68827ead0b7fef3ba98b57f18484acaaec06/config.json).
- <a id="ref-src-shape-mimo26"></a> MiMo-V2.6-Pro-RL publisher [`config.json`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/config.json), text configuration.
- <a id="ref-src-hub-mimo26"></a> MiMo-V2.6-Pro-RL's repo code, [`modeling_mimo_v2.py#L155`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/73875d00b30a89ef8cc353a0b60b0e9f9561952d/modeling_mimo_v2.py#L155) (router GEMM in fp32).
- <a id="ref-src-cfg-mistral-large3"></a> `mistralai/Mistral-Large-3-675B-Instruct-2512` [`params.json`](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/383ffea2c7d60dfd44ca960e8e691709d4fdb9cd/params.json).
- <a id="ref-src-cfg-mixtral"></a> `mistralai/Mixtral-8x7B-v0.1` [`config.json`](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/config.json).
- <a id="ref-src-dropup-r"></a> Nakamura et al., 2025, <em>Drop-Upcycling</em>, arXiv:2502.19261, §5.
- <a id="ref-src-shape-nemotron-ultra"></a> Nemotron 3 Ultra publisher [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4/blob/main/config.json).
- <a id="ref-src-nemorl-freeze"></a> NVIDIA NeMo-RL at fb121a00, [`examples/nemo_gym/nemotron-3-super/stage1_rlvr.yaml#L59-L61`](https://github.com/NVIDIA-NeMo/RL/blob/fb121a00d6b49cffd59e9e13e6c92215008b948e/examples/nemo_gym/nemotron-3-super/stage1_rlvr.yaml#L59-L61) (`async_grpo: enabled: true`, `max_trajectory_age_steps: 1`).
- <a id="ref-src-cfg-granularity"></a> Publisher configs (hidden size / routed expert width, experts / top-k), [`config.json`](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json).
- <a id="ref-src-cfg-latent"></a> Publisher configs, [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/config.json).
- <a id="ref-src-torch-topk"></a> PyTorch `torch.topk` documentation.
- <a id="ref-src-cfg-qwen3next"></a> `Qwen/Qwen3-Next-80B-A3B-Instruct` [`config.json`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json).
- <a id="ref-src-cfg-qwen35"></a> Qwen3.5-397B [`config.json`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json).
- <a id="ref-src-shape-qwen38"></a> Qwen3.8-2.4T-A95B publisher [`config.json`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json).
- <a id="ref-src-hub-q38-ngram"></a> Qwen3.8-Flash-Next on the Hub (rev de4b8e4), [`modeling_qwen4_exp.py#L1262`](https://github.com/huggingface/transformers/blob/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1262).
- <a id="ref-src-ckpt-bias-means"></a> Released weights, one tensor range-read per layer from each safetensors file, [DeepSeek-V3-Base](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base).
- <a id="ref-src-fp32-router-code"></a> Router GEMM cast to fp32 in inference code, [`modeling_deepseek_v32.py#L512`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/deepseek_v32/modeling_deepseek_v32.py#L512).
- <a id="ref-src-shape-step5"></a> Step 5 Preview publisher [`config.json`](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16/blob/main/config.json), text configuration.
- <a id="ref-src-hub-step5-router"></a> Step-5-Preview on the Hub (`stepfun-ai/Step-5-Preview`, rev 364b3b0), [`inference/model.py#L2020-L2030`](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/model.py#L2020-L2030).
- <a id="ref-src-hub-step5-route"></a> Step-5-Preview on the Hub (`stepfun-ai/Step-5-Preview`, rev 364b3b0), [`inference/model.py#L2021-L2025`](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/model.py#L2021-L2025).
- <a id="ref-src-su-qb"></a> Su Jianlin, kexue.fm post 11619, "MoE环游记：6、最优分配促均衡".
- <a id="ref-src-su-k3"></a> Su Jianlin, kexue.fm post 11848, "简单谈谈K3的MoE和Attention".
- <a id="ref-src-cfg-clamp10"></a> `swiglu_limit: 10` in [`ai-sage/GigaChat3.5-432B-A28B`](https://huggingface.co/ai-sage/GigaChat3.5-432B-A28B/blob/d10dcaeccb04ca3186fdfa3bb3874b4474e6b41b/config.json).
- <a id="ref-src-trackio-readme"></a> Trackio [`README.md`](https://github.com/gradio-app/trackio/blob/4bef24c5fd2db622c41cce7c763be504116281a2/README.md) at 4bef24c.
- <a id="ref-src-tf-cohere2-moe"></a> transformers `cohere2_moe` at main ff704ff, [`modeling_cohere2_moe.py#L150-L160`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/cohere2_moe/modeling_cohere2_moe.py#L150-L160).
- <a id="ref-src-tf-gemma4"></a> transformers `gemma4` at main ff704ff, `Gemma4TextRouter`, [`modeling_gemma4.py#L1323`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/gemma4/modeling_gemma4.py#L1323-L1324).
- <a id="ref-src-tf-glm-moe-dsa"></a> transformers `glm_moe_dsa` at main ff704ff, [`modeling_glm_moe_dsa.py#L485`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py#L485).
- <a id="ref-src-tf-inkling"></a> transformers `inkling` at main ff704ff, [`modeling_inkling.py#L360`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/inkling/modeling_inkling.py#L360).
- <a id="ref-src-hub-llama4-route"></a> transformers `llama4` at main ff704ff, [`modeling_llama4.py#L146-L148`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L146-L148).
- <a id="ref-src-tf-llama4"></a> transformers `llama4` at main ff704ff, [`modeling_llama4.py#L150`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L150).
- <a id="ref-src-hf-qwen3moe"></a> transformers main at a96730c8, [`qwen3_moe/modeling_qwen3_moe.py#L257-L264`](https://github.com/huggingface/transformers/blob/a96730c8c97b8efbf35bbaf7f5da33ec99231a49/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L257-L264).
- <a id="ref-src-tf-qwen4-exp"></a> transformers `qwen4_exp` at main ff704ff, [`modeling_qwen4_exp.py#L964`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L964).
- <a id="ref-src-tf-zaya"></a> transformers `zaya` at main ff704ff, [`modeling_zaya.py#L538`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/zaya/modeling_zaya.py#L538).
- <a id="ref-src-trl-is"></a> TRL, `trl/trainer/grpo_config.py` at 3749f2a, [`importance_sampling_level`](https://github.com/huggingface/trl/blob/3749f2a59fdcd3b6435243faa44eedf2903bc30e/trl/trainer/grpo_config.py#L208-L213).
- <a id="ref-src-cfg-maverick"></a> `unsloth/Llama-4-Maverick-17B-128E-Instruct` [`config.json`](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json), `text_config`.
- <a id="ref-src-vllm-dbo"></a> vLLM at 790be385, [`vllm/config/parallel.py#L275-L276`](https://github.com/vllm-project/vllm/blob/790be385c8a69f45ec9a7a85ef00836d1684060f/vllm/config/parallel.py#L275-L276).
- <a id="ref-src-ultraep-f11"></a> Wei et al., 2026, <em>UltraEP</em>, arXiv:2606.04101, §8.2 and Fig. 11 (training, resumed at global batch 3,500 for 20 more).
- <a id="ref-src-dsvl2-bias"></a> Wu et al., 2024, <em>DeepSeek-V</em>, arXiv:2412.10302, §2.
- <a id="ref-src-mimo-r3"></a> Xiaomi, 2026, <em>MiMo-V2-Flash Technical Report</em>, arXiv:2601.02780.
- <a id="ref-src-cfg-glm45air"></a> `zai-org/GLM-4.5-Air` [`config.json`](https://huggingface.co/zai-org/GLM-4.5-Air/blob/a24ceef6ce4f3536971efe9b778bdaa1bab18daa/config.json).
- <a id="ref-src-zaya1-adamw"></a> Zyphra, 2026, <em>ZAYA1-8B Technical Report</em>, arXiv:2605.05365, §II-A2.

<a id="source-notes"></a>

## 引文注释

<a id="note-aa-open-top"></a> **1** · [参考文献](#ref-src-aa-open-top)

Artificial Analysis Intelligence Index v5.0.1, [open-weights models](https://artificialanalysis.ai/models/open-source)

29 open-weights releases have a score, one row per release at its highest-scoring effort level. Ranks 1 to 11 and 14 to 20 list total and active parameters (MoE); #12 Nanbeige4.3-33B (20.4) and #13 Qwen3.8 27B (Xhigh) (20.1) list one parameter count (dense), and each model's `config.json` on the Hugging Face Hub agrees (expert counts for the MoEs, none for these two); 21 of the 29 are MoEs. Highest MoE per lab, top five labs: DeepSeek V4.1 Flash 1017 (Max) 32.6, GLM-5.3 (Max) (Z AI) 31.7, MiMo-V2.6-Pro (Xiaomi) 29.9, Ling 3.1 Flash 1019 (InclusionAI) 29.6, MiniMax-M3.1-Flash 29.1; then Step 5 Preview (StepFun) 28.5, Mistral Large 4 (High) (Mistral) 26.1, Muse Spark Open (Xhigh) (Meta) 24.9. Kimi K3 is not ranked: Artificial Analysis marks it deprecated. The figure places each model at the release date Artificial Analysis lists.

<a id="note-stp-dense"></a> **2** · [参考文献](#ref-doc-0)

[The Smol Training Playbook](https://huggingfacetb-smol-training-playbook.hf.space/)

Hugging Face · 2025

The Smol Training Playbook (Hugging Face, published Oct. 30, 2025; [huggingfacetb-smol-training-playbook.hf.space](https://huggingfacetb-smol-training-playbook.hf.space/))

> We went with a dense transformer rather than MoE or hybrid

> Since we're not using a mixture-of-experts architecture, we don't need expert parallelism

<a id="note-pyxis-readme"></a> **3** · [参考文献](#ref-doc-9)

[pyxis](https://github.com/NVIDIA/pyxis)

NVIDIA · GitHub

[NVIDIA/pyxis README (github.com/NVIDIA/pyxis)](https://github.com/NVIDIA/pyxis)

> Pyxis is a SPANK plugin for the Slurm Workload Manager. It allows unprivileged cluster users to run containerized tasks through the command.

<a id="note-enroot-readme"></a> **4** · [参考文献](#ref-doc-10)

[enroot](https://github.com/NVIDIA/enroot)

NVIDIA · GitHub

[NVIDIA/enroot README (github.com/NVIDIA/enroot)](https://github.com/NVIDIA/enroot)

> A simple, yet powerful tool to turn traditional container/OS images into unprivileged sandboxes

> …provides facilities to import well known container image formats (e.g. Docker)

<a id="note-hf-jobs-pricing"></a> **5** · [参考文献](#ref-src-hf-jobs-pricing)

Hugging Face, [Jobs, Pricing and Billing](https://huggingface.co/docs/hub/jobs-pricing)

"Jobs are available to any user or organization with a positive credit balance. The monthly compute credits included with a PRO, Team, or Enterprise subscription count towards that balance"; "Billing on Jobs is based on hardware usage and is computed by the minute"; GPU table, "8x Nvidia H200 | 184 vCPU | 2048 GB | 1128 GB | 24000 GB | $40.00".

<a id="note-hf-jobs-hardware"></a> **6** · [参考文献](#ref-src-hf-jobs-hardware)

`hf jobs hardware`

26 flavors; the eight-GPU ones are `a100x8`, `h200x8` ("8x H200 (1128 GB)", $40.00 per hour), `l40sx8` and `rtx-pro-6000x8`; `h200` lists "1x H200 (141 GB)". `hf jobs run --help`: `IMAGE COMMAND...` arguments, `--flavor`, `--timeout` ("int with s (seconds, default), m (minutes), h (hours) or d (days)").

<a id="note-hf-jobs-guide"></a> **7** · [参考文献](#ref-src-hf-jobs-guide)

Hugging Face, [Run and manage Jobs](https://huggingface.co/docs/huggingface_hub/en/guides/jobs)

a job is defined by "a command to run ..., a Docker Image from Hugging Face Spaces or Docker Hub, and a hardware flavor"; GPU example `hf jobs run --name gpu-check --flavor a10g-small pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel python -c "import torch; print(torch.cuda.get_device_name())"`; "Jobs have a default timeout (30 minutes), after which they will automatically stop".

<a id="note-dcgm-levels"></a> **8** · [参考文献](#ref-doc-7)

[DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

NVIDIA · DCGM documentation

NVIDIA DCGM documentation, "DCGM Diagnostics" (https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)

> DCGM Diagnostics

> Level 1 tests to use as a readiness metric

<a id="note-aws-nccl-image"></a> **9** · [参考文献](#ref-doc-12)

[awsome-distributed-ai, NCCL test recipes](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/nccl-tests)

AWS Labs · GitHub

AWS Labs, [NCCL test recipes](https://github.com/awslabs/awsome-distributed-ai/tree/main/micro-benchmarks/nccl-tests), runtime preparation and image setup

<a id="note-enroot-import"></a> **10** · [参考文献](#ref-doc-10)

[enroot](https://github.com/NVIDIA/enroot)

NVIDIA · GitHub

NVIDIA Enroot, [import command](https://github.com/NVIDIA/enroot/blob/main/doc/cmd/import.md), Usage

<a id="note-nccl-tests-build"></a> **11** · [参考文献](#ref-doc-11)

[nccl-tests](https://github.com/NVIDIA/nccl-tests)

NVIDIA · GitHub

NVIDIA, [nccl-tests README, Build](https://github.com/NVIDIA/nccl-tests#build)

<a id="note-hub-gated"></a> **12** · [参考文献](#ref-src-hub-gated)

Hugging Face Hub API, [`api/models/meta-llama/Llama-3.2-1B`](https://huggingface.co/api/models/meta-llama/Llama-3.2-1B)

returns `"gated": "manual"`; [`api/models/unsloth/Llama-3.2-1B`](https://huggingface.co/api/models/unsloth/Llama-3.2-1B) and [`api/datasets/HuggingFaceFW/fineweb-edu`](https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu) return `"gated": false`.

<a id="note-datatrove-skip"></a> **13** · [参考文献](#ref-src-datatrove-skip)

datatrove, `src/datatrove/executor/base.py` [L30](https://github.com/huggingface/datatrove/blob/2c895af7a95010a96fa53e2dc77cc0ce92799e3f/src/datatrove/executor/base.py#L30)

> …whether to skip tasks that were completed in previous runs

<a id="note-trackio-readme"></a> **14** · [参考文献](#ref-src-trackio-readme)

Trackio [`README.md`](https://github.com/gradio-app/trackio/blob/4bef24c5fd2db622c41cce7c763be504116281a2/README.md) at 4bef24c

L23 "a lightweight, free experiment tracking library built by Hugging Face"; L26 "local-first, because you shouldn't need to make an account to log data"; L27 logs "stored in SQLite database"; L42-L45 "API compatible" with wandb's init, log and finish calls, a "Drop-in replacement" via `import trackio as wandb`; L49 "dashboard runs locally by default ... you can also log metrics to a Hugging Face Space with `space_id`"; L54 "Everything here, including hosting on Hugging Face, is free!"

<a id="note-step35-f4"></a> **15** · [参考文献](#ref-2602.10604)

[Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)

Ailin Huang, Ang Li, Aobo Kong et al. · 2026 · arXiv:2602.10604

[§4.1.3 Localized Activation Blow-up in MoE Layers](https://arxiv.org/html/2602.10604#S4.F4)

Figure 4: Analysis of expert activation stability and mitigation strategies.

> …training loss appears indistinguishable

> …effectively bounds maximum norms

<a id="note-hub-dsv41"></a> **16** · [参考文献](#ref-src-hub-dsv41)

DeepSeek-V4.1-Flash's own inference code, [`model.py#L811`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/2cba9e42aa026125f3ed06c6d98c1db82f7ca027/inference/model.py#L811) (router GEMM in fp32, divided by `gate_temp`, 1.0 by default)

The DeepSeek-V4.1-Flash-1017 checkpoint (Hub rev 1bae0e1), the version on the Artificial Analysis index, has an identical `config.json`.

<a id="note-tf-gemma4"></a> **17** · [参考文献](#ref-src-tf-gemma4)

transformers `gemma4` at main ff704ff, `Gemma4TextRouter`, [`modeling_gemma4.py#L1323`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/gemma4/modeling_gemma4.py#L1323-L1324)

RMSNorm on the router input, times a learned scale and hidden_size^-0.5, [L1326-L1329](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/gemma4/modeling_gemma4.py#L1326-L1329) (projection, softmax in fp32), [L1338-L1341](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/gemma4/modeling_gemma4.py#L1338-L1341) (renormalize, then per-expert scale); `num_experts: 128`, `top_k_experts: 8` in google/gemma-4-26b-a4b's config.

<a id="note-tf-glm-moe-dsa"></a> **18** · [参考文献](#ref-src-tf-glm-moe-dsa)

transformers `glm_moe_dsa` at main ff704ff, [`modeling_glm_moe_dsa.py#L485`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/glm_moe_dsa/modeling_glm_moe_dsa.py#L485)

router GEMM in fp32; `moe_router_dtype: float32` in the config.

<a id="note-tf-inkling"></a> **19** · [参考文献](#ref-src-tf-inkling)

transformers `inkling` at main ff704ff, [`modeling_inkling.py#L360`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/inkling/modeling_inkling.py#L360)

router GEMM in the model dtype, [L371-L372](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/inkling/modeling_inkling.py#L371-L372) (log-sigmoid, normalized over the top-k and the shared experts), [L374](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/inkling/modeling_inkling.py#L374) (route scale times a learned global scale); `route_scale: 8.0`, `n_shared_experts: 2` in the config.

<a id="note-hub-kimi-k3"></a> **20** · [参考文献](#ref-src-hub-kimi-k3)

Kimi K3's repo code, [`modeling_kimi_linear.py#L707-L712`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L707-L712) (router GEMM in fp32, sigmoid)

The gate never reads the config's `temperature`.

<a id="note-k3-qat"></a> **21** · [参考文献](#ref-doc-5)

[Kimi K3 tech report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)

Kimi Team · GitHub, MoonshotAI/Kimi-K3

Kimi K3 tech report ([github.com/MoonshotAI/Kimi-K3, `k3_tech_report.pdf`](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)), §4.1.4 Deployment-Aware Post-Training, p. 14

> …while all non-expert components (attention projections, latent MoE projections, shared experts, and MoE routers) remain in higher precision

<a id="note-hub-mimo26"></a> **22** · [参考文献](#ref-src-hub-mimo26)

MiMo-V2.6-Pro-RL's repo code, [`modeling_mimo_v2.py#L155`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/73875d00b30a89ef8cc353a0b60b0e9f9561952d/modeling_mimo_v2.py#L155) (router GEMM in fp32)

<a id="note-tf-cohere2-moe"></a> **23** · [参考文献](#ref-src-tf-cohere2-moe)

transformers `cohere2_moe` at main ff704ff, [`modeling_cohere2_moe.py#L150-L160`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/cohere2_moe/modeling_cohere2_moe.py#L150-L160)

router GEMM in the model dtype, softmax or sigmoid, renormalization only with `norm_topk_prob`; North-Mini-Code's config sets `expert_selection_fn: sigmoid`, `norm_topk_prob: false`.

<a id="note-tf-qwen4-exp"></a> **24** · [参考文献](#ref-src-tf-qwen4-exp)

transformers `qwen4_exp` at main ff704ff

router GEMM in the model dtype at L963; [`modeling_qwen4_exp.py#L964`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L964) (softmax over all experts), [`modeling_qwen4_exp.py#L966`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L966-L967) (top-k renormalized when `norm_topk_prob`), which defaults to True ([`configuration_qwen4_exp.py#L162`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen4_exp/configuration_qwen4_exp.py#L162)); the router has no routed scaling factor ([`modeling_qwen4_exp.py#L952`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L952-L970) (whole router)).

<a id="note-hub-step5-router"></a> **25** · [参考文献](#ref-src-hub-step5-router)

Step-5-Preview on the Hub (`stepfun-ai/Step-5-Preview`, rev 364b3b0)

`config.json` `text_config` has `moe_num_experts: 352`, `moe_top_k: 8`, `norm_expert_weight: true`, `moe_router_scaling_factor: 3.0`, `use_moe_router_bias: true`, `need_fp32_gate: true`; [`inference/model.py#L2020-L2030`](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/model.py#L2020-L2030): logits from fp32 inputs and weights, a sigmoid, top-k on sigmoid plus bias, weights without the bias, divided by their sum, times the scaling factor; no temperature or soft-cap. StepFun's technical blog (platform.stepfun.ai/blog/inside-step-5-preview) trains in mixed-precision FP8 with FP32 hidden states and RMSNorm scales, and gives no router precision.

<a id="note-tf-zaya"></a> **26** · [参考文献](#ref-src-tf-zaya)

transformers `zaya` at main ff704ff, [`modeling_zaya.py#L538`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/zaya/modeling_zaya.py#L538)

down-projection to the 256-wide router, [L544-L545](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/zaya/modeling_zaya.py#L544-L545) (router MLP, softmax), [L552](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/zaya/modeling_zaya.py#L552) (the extra skip expert); `num_experts: 16`, `num_experts_per_tok: 1`, `router_hidden_size: 256` in the config.

<a id="note-dsv4-sqrtsp"></a> **27** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§2.1 Designs Inherited from DeepSeek-V3](https://arxiv.org/html/2606.19348#S2.SS1)

> Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·))

<a id="note-lossfree-softmax"></a> **28** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

[Appendix C Experiments with Softmax Gate](https://arxiv.org/html/2408.15664#A3)

> Adjusting the per-expert bias for the softmax gate is more challenging due to the normalization property of softmax, which makes the score gap between two experts sensitive to the scores of other experts

<a id="note-krajewski25-t6"></a> **29** · [参考文献](#ref-2506.02890)

[Scaling Fine-Grained MoE Beyond 50B Parameters: Empirical Evaluation and Practical Insights](https://arxiv.org/abs/2506.02890)

Jakub Krajewski, Marcin Chochowski, Daniel Korzekwa · 2025 · arXiv:2506.02890

[Table 6](https://arxiv.org/html/2506.02890#S4.T6)

Validation loss for training models with different orders of softmax and Top-k.

<a id="note-cfg-dsv3"></a> **30** · [参考文献](#ref-src-cfg-dsv3)

DeepSeek-V3 [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json)

`routed_scaling_factor: 2.5`, `num_experts_per_tok: 8`.

<a id="note-tf-llama4"></a> **31** · [参考文献](#ref-src-tf-llama4)

transformers `llama4` at main ff704ff, [`modeling_llama4.py#L150`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L150)

sigmoid of the top-k router logit, [L169](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L169) (`routed_in = routed_in * router_scores`: the score multiplies the expert's input), [L79-L81](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L79-L81) (bias-free SwiGLU experts: `bmm` with `gate_up_proj`, then `up * act_fn(gate)` and `down_proj`); `num_experts_per_tok: 1` in the Scout and Maverick `config.json` (unsloth mirrors of the gated Meta repos).

<a id="note-skywork-eq6"></a> **32** · [参考文献](#ref-2406.06563)

[Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models](https://arxiv.org/abs/2406.06563)

Tianwen Wei, Bo Zhu, Liang Zhao et al. · 2024 · arXiv:2406.06563

[§4.1 Gating Logit Normalization](https://arxiv.org/html/2406.06563#S4.SS1)

<a id="note-grok2-softcap"></a> **33** · [参考文献](#ref-src-grok2-softcap)

Grok 2, [`config.json`](https://huggingface.co/xai-org/grok-2/blob/daf4395a80ad177386cfe39641b64fc12b1d70ed/config.json)

<a id="note-skywork-f2"></a> **34** · [参考文献](#ref-2406.06563)

[Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models](https://arxiv.org/abs/2406.06563)

Tianwen Wei, Bo Zhu, Liang Zhao et al. · 2024 · arXiv:2406.06563

[Figure 2](https://arxiv.org/html/2406.06563#S4.F2)

A comparison of gate distribution with and without logit normalization.

<a id="note-skywork-f3"></a> **35** · [参考文献](#ref-2406.06563)

[Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models](https://arxiv.org/abs/2406.06563)

Tianwen Wei, Bo Zhu, Liang Zhao et al. · 2024 · arXiv:2406.06563

[Figure 3](https://arxiv.org/html/2406.06563#S4.F3)

Top left: Training loss curves for MoE models with and without gating normalization, illustrating that gating normalization contributes to a moderate improvement in loss.

<a id="note-xmoe-t3"></a> **36** · [参考文献](#ref-2204.09179)

[On the Representation Collapse of Sparse Mixture of Experts](https://arxiv.org/abs/2204.09179)

Zewen Chi, Li Dong, Shaohan Huang et al. · 2022 · arXiv:2204.09179

Table 3

Ablation studies of X-MoE components.

<a id="note-torch-topk"></a> **37** · [参考文献](#ref-src-torch-topk)

PyTorch `torch.topk` documentation

it specifies `largest` and `sorted` ("will make sure that the returned k elements are themselves sorted") and says nothing about which index wins a tie.

<a id="note-stmoe-s34"></a> **38** · [参考文献](#ref-2202.08906)

[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)

Barret Zoph, Irwan Bello, Sameer Kumar et al. · 2022 · arXiv:2202.08906

[§3.4 Selecting a Precision Format: Trading Efficiency and Stability, Sparse expert models are sensitive to roundoff errors because they have more exponential functions due to the routers](https://arxiv.org/html/2202.08906#S3.SS4.SSS0.Px2)

> …can exacerbate roundoff errors ... and lead to training instabilities

> …penalizes large logits into the gating network

<a id="note-fp32-router-code"></a> **39** · [参考文献](#ref-src-fp32-router-code)

Router GEMM cast to fp32 in inference code

transformers at main ff704ff, [`modeling_deepseek_v32.py#L512`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/deepseek_v32/modeling_deepseek_v32.py#L512) (DeepSeek-V3.2) and [`modeling_glm4_moe.py#L283`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/glm4_moe/modeling_glm4_moe.py#L283) (GLM-4.5); Kimi K2.5's repo code, [`modeling_deepseek.py#L445-L446`](https://huggingface.co/moonshotai/Kimi-K2.5/blob/4d01dfe0332d63057c186e0b262165819efb6611/modeling_deepseek.py#L445-L446).

<a id="note-switch-t2"></a> **40** · [参考文献](#ref-2101.03961)

[Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://arxiv.org/abs/2101.03961)

William Fedus, Barret Zoph, Noam Shazeer · 2021 · arXiv:2101.03961

[Table 2](https://arxiv.org/html/2101.03961#S2.T2)

Selective precision.

<a id="note-stmoe-t4"></a> **41** · [参考文献](#ref-2202.08906)

[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)

Barret Zoph, Irwan Bello, Sameer Kumar et al. · 2022 · arXiv:2202.08906

[§3.3 Stability and Quality Tradeoffs when Constraining Activations and Gradients](https://arxiv.org/html/2202.08906#S3.T4)

Table 4: Constraining weight updates and router logits.

> We choose a value of c_z=0.001 based on the best model quality after pre-training with a hyperparameter sweep

<a id="note-dsv3-noz"></a> **42** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

<a id="note-zhou22-ec"></a> **43** · [参考文献](#ref-2202.09368)

[Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368)

Yanqi Zhou, Tao Lei, Hanxiao Liu et al. · 2022 · arXiv:2202.09368

<a id="note-hub-dsv4pro-route"></a> **44** · [参考文献](#ref-src-hub-dsv4pro-route)

DeepSeek-V4-Pro's own inference code, [`model.py#L556`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L556) (hash routing when `layer_id < n_hash_layers`)

<a id="note-hub-v41-engram"></a> **45** · [参考文献](#ref-src-hub-v41-engram)

DeepSeek-V4.1-Flash on the Hub (rev 314113f)

`config.json` `engram_layer_ids: [1, 14]`, `engram_max_ngram_size: 4`; `model.safetensors.index.json` holds `layers.1.engram.*` and `layers.14.engram.*` and no other Engram layer; [`inference/engram.py#L90`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/engram.py#L90) (each position hashed as 2-gram up to `max_ngram_size`-gram), [`inference/model.py#L106`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L106) ("n-gram hash lookups added into the residual stream at a few layers").

<a id="note-hub-llama4-route"></a> **46** · [参考文献](#ref-src-hub-llama4-route)

transformers `llama4` at main ff704ff, [`modeling_llama4.py#L146-L148`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L146-L148)

: `Llama4Router` runs `torch.topk(router_logits, self.top_k, dim=1)` over the expert axis for each token, so each token picks its experts (token choice, with `num_experts_per_tok` 1 plus an always-on shared expert, [L163](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/llama4/modeling_llama4.py#L163)); no token-id table.

<a id="note-hub-q38-ngram"></a> **47** · [参考文献](#ref-src-hub-q38-ngram)

Qwen3.8-Flash-Next on the Hub (rev de4b8e4)

`config.json` `ngram_size: 3`, `ngram_vocab_size_base: 20000000`, `ple_layer_ids: [2]`; README "N-gram Embedding: 20,000,000 (bigrams/trigrams at layer 2)" and "51B n-gram embedding"; `model.safetensors.index.json` holds `ple.ple_embedding.ngram_embedding.*` only under `layers.1`. transformers `qwen4_exp` ([`modeling_qwen4_exp.py#L1262`](https://github.com/huggingface/transformers/blob/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1262)) matches `ple_layer_ids` against `layer_idx + 1`, so the README's layer 2 is layer 1 counted from 0; [L1154](https://github.com/huggingface/transformers/blob/a672eb5f474b8b30173e9f96eab66adf292da635/src/transformers/models/qwen4_exp/modeling_qwen4_exp.py#L1154) hashes n-grams from 2 to `ngram_size`.

<a id="note-hub-step5-route"></a> **48** · [参考文献](#ref-src-hub-step5-route)

Step-5-Preview on the Hub (`stepfun-ai/Step-5-Preview`, rev 364b3b0)

`config.json` `moe_num_experts: 352`, `moe_top_k: 8`, `use_moe_router_bias: true`, no hash, n-gram or Engram key; [`inference/model.py#L2021-L2025`](https://huggingface.co/stepfun-ai/Step-5-Preview/blob/364b3b03fed2477aa0953fe855a2c4c8c48ee3cc/inference/model.py#L2021-L2025) ("Pick `top_k` experts per token", a `torch.topk` over each token's scores).

<a id="note-lossfree-s52"></a> **49** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

[§5.2 Load Balancing and Future Token Leakage](https://arxiv.org/html/2408.15664#S5.SS2)

> EC ensures perfect load balance ... However, this approach inherently leads to a severe issue of future token leakage

<a id="note-et-ec-causal"></a> **50** · [参考文献](#ref-2603.11535)

[Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing](https://arxiv.org/abs/2603.11535)

Hanchi Sun, Yixin Liu, Yonghui Wu et al. · 2026 · arXiv:2603.11535

§2 and §3

> …depends on all tokens' scores ... including future tokens unavailable during inference

> …z_{t,i} depends only on r_{t,i} and the global threshold c_i, routing is fully causal while satisfying load balancing in expectation

<a id="note-et-t1"></a> **51** · [参考文献](#ref-2603.11535)

[Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing](https://arxiv.org/abs/2603.11535)

Hanchi Sun, Yixin Liu, Yonghui Wu et al. · 2026 · arXiv:2603.11535

[Table 1](https://arxiv.org/html/2603.11535#S4.T1)

Main results comparing Expert Choice (EC), Token Choice (TC), and Expert Threshold (ET) routing.

<a id="note-lossfree-maxvio"></a> **52** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

[§4.1 Experimental Setups](https://arxiv.org/html/2408.15664#S4.SS1)

<a id="note-dsv4-s41"></a> **53** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§4.1 Data Construction](https://arxiv.org/html/2606.19348#S4.SS1)

> …use the Hash routing strategy for the first 3 MoE layers

<a id="note-dsv4-gate-code"></a> **54** · [参考文献](#ref-src-dsv4-gate-code)

DeepSeek-V4-Pro Hub `inference/model.py`, `Gate` ([L546](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L546))

[L577](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L577) `indices = self.tid2eid[input_ids]`, [L580](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L580) `weights = original_scores.gather(1, indices)`, [L560](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/inference/model.py#L560) `self.bias = None` in hash layers.

<a id="note-dsv4-s21"></a> **27** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§2.1 Designs Inherited from DeepSeek-V3](https://arxiv.org/html/2606.19348#S2.SS1)

> The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID

> …we remove the constraint on the number of routing target nodes

<a id="note-roller-s52"></a> **55** · [参考文献](#ref-2106.04426)

[Hash Layers For Large Sparse Models](https://arxiv.org/abs/2106.04426)

Stephen Roller, Sainbayar Sukhbaatar, Arthur Szlam et al. · 2021 · arXiv:2106.04426

[§5.2 Experimental Setup](https://arxiv.org/html/2106.04426#S5.SS2)

> …either outperforms or is competitive with ... Switch Transformers and BASE Layers

<a id="note-engram-s23"></a> **56** · [参考文献](#ref-src-engram-s23)

Cheng et al., 2026, <em>Conditional Memory via Scalable Lookup</em>, arXiv:2601.07372, §2.2 (suffix N-grams of canonical token ids, retrieved by hashing into embedding tables) and §2.3

"The Engram module is integrated into the backbone via a residual connection".

<a id="note-dsv41-s242"></a> **57** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

§2.4.2

> Each module uses $N$-gram orders $\\{2,3,4\\}$, with 8 hash heads

> The modules are placed at layers 1 and 14 (zero-indexed)

<a id="note-dsv41-engram"></a> **58**

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

[§4.2.1 Model Setups](https://arxiv.org/html/2609.19969#S4.SS2.SSS1)

> …multi-head hashing

> We employ MoE layers in all Transformer blocks

<a id="note-cfg-v4flash-rs"></a> **59** · [参考文献](#ref-src-cfg-v4flash-rs)

DeepSeek-V4-Flash [`config.json`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json)

`routed_scaling_factor: 1.5`, `norm_topk_prob: true`, `num_experts_per_tok: 6`; transformers at main ff704ff multiplies the renormalized weights by it in both the learned and the hash router, [`modeling_deepseek_v4.py#L1082`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L1082) and [L1113](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py#L1113).

<a id="note-clark-appd"></a> **60** · [参考文献](#ref-2202.01169)

[Unified Scaling Laws for Routed Language Models](https://arxiv.org/abs/2202.01169)

Aidan Clark, Diego de las Casas, Aurelia Guy et al. · 2022 · arXiv:2202.01169

[Appendix D Architectural Variations](https://arxiv.org/html/2202.01169#A4)

> …s-base scales well with routing frequency, but hash degrades in performance as shown in Fig. 11. At a single routed layer, hash has the lowest validation loss across model sizes

> …hash flattens at higher frequencies

<a id="note-roller-hashfn"></a> **61** · [参考文献](#ref-2106.04426)

[Hash Layers For Large Sparse Models](https://arxiv.org/abs/2106.04426)

Stephen Roller, Sainbayar Sukhbaatar, Arthur Szlam et al. · 2021 · arXiv:2106.04426

[§3.1 Hash Functions](https://arxiv.org/html/2106.04426#S5.T2)

Table 2: Comparison of Models on RoBERTa+cc100en Data.

> …greedily assigning the most frequent tokens to the emptiest buckets

> …balanced assignment ... is more balanced, see Figure 4

<a id="note-dsv3-alpha"></a> **62** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

> For the balance loss, we set α to 0.0001

<a id="note-balance-dsv41"></a> **63** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

[§2.1.1 Multimodal Architecture](https://arxiv.org/html/2609.19969#S2.SS1.SSS1)

<a id="note-balance-k3"></a> **64** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[§2.3.3 Quantile Balancing](https://arxiv.org/html/2607.24653#S2.SS3.SSS3)

<a id="note-balance-longcat"></a> **65** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§2.1.1 Computational Budget Control](https://arxiv.org/html/2509.01322#S2.SS1.SSS1)

<a id="note-balance-mimo26"></a> **66** · [参考文献](#ref-2610.11959)

[MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959)

Xiaomi LLM-Core Team, Zongming Qiao, Ziyue Hua et al. · 2026 · arXiv:2610.11959

[Figure 11](https://arxiv.org/html/2610.11959#S5.F11)

MiMo-V2.6-Pro expert-load balance at decoder layer 9 (384 experts) during RL, comparing runs with and without freezing the router.

<a id="note-balance-qwen3"></a> **67** · [参考文献](#ref-2505.09388)

[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

An Yang, Anfeng Li, Baosong Yang et al. · 2025 · arXiv:2505.09388

architecture section

<a id="note-hf-qwen3moe"></a> **68** · [参考文献](#ref-src-hf-qwen3moe)

transformers main at a96730c8, [`qwen3_moe/modeling_qwen3_moe.py#L257-L264`](https://github.com/huggingface/transformers/blob/a96730c8c97b8efbf35bbaf7f5da33ec99231a49/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L257-L264)

softmax over all experts, top-k, divided by the top-k sum only `if self.norm_topk_prob`; no shared expert, sigmoid, selection bias or scaling factor in the file (grep); [`configuration_qwen3_moe.py#L51-L53`](https://github.com/huggingface/transformers/blob/a96730c8c97b8efbf35bbaf7f5da33ec99231a49/src/transformers/models/qwen3_moe/configuration_qwen3_moe.py#L51-L53) `attribute_map = {"num_experts": "num_local_experts"}`, L106 `norm_topk_prob: bool = False`.

<a id="note-dsmoe-device"></a> **69** · [参考文献](#ref-2401.06066)

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)

Damai Dai, Chengqi Deng, Chenggang Zhao et al. · 2024 · arXiv:2401.06066

§3.3

> …it becomes unnecessary to enforce strict balance constraints at the expert level, because excessive constraints on load balance will compromise model performance

> …we set a small expert-level balance factor to mitigate the risk of routing collapse, and meanwhile set a larger device-level balance factor

<a id="note-dsv2-coeffs"></a> **70** · [参考文献](#ref-2405.04434)

[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2405.04434

[§3.1.2 Hyper-Parameters](https://arxiv.org/html/2405.04434#S3.SS1.SSS2)

> As for balance losses, we set α1 to 0.003, α2 to 0.05, and α3 to 0.02

<a id="note-dsv3-nodevice"></a> **42** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

<a id="note-deepinfer-eplb"></a> **71** · [参考文献](#ref-doc-1)

[DeepSeek V4.1 Flash 大规模推理部署实践 (the DeepInfer release post)](https://zhuanlan.zhihu.com/p/2095560295930508953)

DeepSeek-AI · Zhihu

DeepSeek-AI, <em>DeepSeek V4.1 Flash 大规模推理部署实践</em> (the DeepInfer release post), [Zhihu](https://zhuanlan.zhihu.com/p/2095560295930508953), section Expert-Parallel Load Balancer

> Measured = 1.090

<a id="note-yuan3-t1"></a> **72** · [参考文献](#ref-2601.14327)

[Yuan3.0 Ultra: A Trillion-Parameter Enterprise-Oriented MoE LLM](https://arxiv.org/abs/2601.14327)

YuanLab.ai, Shawn Wu, Jiangang Luo et al. · 2026 · arXiv:2601.14327

[Table 1](https://arxiv.org/html/2601.14327#S3.T1)

The impact of the hyperparameters of \\alpha and \\beta on training performance, and comparison among different auxiliary load balancing loss methods with different coefficient.

> …sequence-wise auxiliary loss from DeepSeek-V3

<a id="note-yuan3-l144"></a> **73**

[Yuan3.0 Ultra: A Trillion-Parameter Enterprise-Oriented MoE LLM](https://arxiv.org/abs/2601.14327)

YuanLab.ai, Shawn Wu, Jiangang Luo et al. · 2026 · arXiv:2601.14327

[§3.4.1 Sensitivity Analysis of Pruning Hyper-parameters](https://arxiv.org/html/2601.14327#S3.F5)

Figure 5: At the stable stage of pre-training (80B tokens), the token loads of individual experts under different auxiliary loss coefficient are illustrated, with experts sorted in descending order of token count.

> …substantially enforces load balancing across experts ... but this comes at the cost of degraded model accuracy

> …noticeable imbalance remains: in this case, the maximum token disparity within a layer can still reach approximately 13.6×

<a id="note-motif3-aux"></a> **74** · [参考文献](#ref-2608.09119)

[Motif 3: Technical Report](https://arxiv.org/abs/2608.09119)

Junghwan Lim, Joon Son Chung, Sungmin Lee et al. · 2026 · arXiv:2608.09119

[§4.2 MoE Training Stabilization, FP32 routing and selective load balancing](https://arxiv.org/html/2608.09119#S4.SS2.SSS0.Px1)

> …the earliest MoE layers were more susceptible to expert-load imbalance

> …we assign them stronger layer-specific auxiliary loss weights

<a id="note-lossfree-t2"></a> **75** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

Table 2 (validation set)

> Loss-Controlled

> 9.50, 0.04. §4.1: the baseline sets

<a id="note-lossfree-f2"></a> **76** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

Fig. 2 (1B, MaxVio_global against validation perplexity, read off the plot)

<a id="note-sigma-early"></a> **77** · [参考文献](#ref-2512.16248)

[Sigma-MoE-Tiny Technical Report](https://arxiv.org/abs/2512.16248)

Qingguo Hu, Zhenghao Lin, Ziyue Yang et al. · 2025 · arXiv:2512.16248

[§2.2.2 Progressive Sparsification Scheduling](https://arxiv.org/html/2512.16248#S2.SS2.SSS2)

> …routing collapse in the lower layers

> …takes a shortcut by driving p towards a uniform distribution

<a id="note-qiu-l57"></a> **78** · [参考文献](#ref-2501.11873)

[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)

Zihan Qiu, Zeyu Huang, Bo Zheng et al. · 2025 · arXiv:2501.11873

[§2.2 Load-balancing Loss](https://arxiv.org/html/2501.11873#S2.SS2)

> …contains the domain-specific sequences

> …the router is still pushed to distribute tokens uniformly to all experts, thereby hurting MoE performance and preventing specialization

<a id="note-qiu-t1"></a> **79** · [参考文献](#ref-2501.11873)

[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)

Zihan Qiu, Zeyu Huang, Bo Zheng et al. · 2025 · arXiv:2501.11873

[Table 1](https://arxiv.org/html/2501.11873#S4.T1)

Performance of different balance methods and Balance BSZ.

<a id="note-qiu-s42"></a> **80** · [参考文献](#ref-2501.11873)

[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)

Zihan Qiu, Zeyu Huang, Bo Zheng et al. · 2025 · arXiv:2501.11873

[§4.2 Main Results](https://arxiv.org/html/2501.11873#S4.SS2)

> …methods using global-batch balance may experience local computational imbalance

<a id="note-qiu-t5"></a> **81** · [参考文献](#ref-2501.11873)

[Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models](https://arxiv.org/abs/2501.11873)

Zihan Qiu, Zeyu Huang, Bo Zheng et al. · 2025 · arXiv:2501.11873

[Table 5](https://arxiv.org/html/2501.11873#S5.T5)

Performance and speed (seconds per iteration) in 43A6.6B setting.

> ; our copy L262:

<a id="note-dsv2-seq"></a> **82** · [参考文献](#ref-2405.04434)

[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2405.04434

[§2.2.3 Auxiliary Loss for Load Balance, Expert-Level Balance Loss](https://arxiv.org/html/2405.04434#S2.SS2.SSS3.Px1)

> T denotes the number of tokens in a sequence

> …we only employ a small expert-level balance loss with $\\alpha_{1}=0.001$, and do not employ device-level balance loss and communication balance loss for it

<a id="note-dsv3-seqwhy"></a> **42** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing, Complementary Sequence-Wise Auxiliary Loss](https://arxiv.org/html/2412.19437#S2.SS1.SSS2.Px3)

> …to prevent extreme imbalance within any single sequence, we also employ a complementary sequence-wise balance loss

<a id="note-dsv3-s453"></a> **83** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§4.5.3 Batch-Wise Load Balance VS. Sequence-Wise Load Balance](https://arxiv.org/html/2412.19437#S4.SS5.SSS3)

> 2.258 (using a sequence-wise auxiliary loss), 2.253 (using the auxiliary-loss-free method), and 2.253 (using a batch-wise auxiliary loss)

<a id="note-slicing-f12"></a> **84** · [参考文献](#ref-2605.11689)

[Slicing and Dicing: Configuring Optimal Mixtures of Experts](https://arxiv.org/abs/2605.11689)

Margaret Li, Sneha Kudugunta, Danielle Rothermel et al. · 2026 · arXiv:2605.11689

[Figure 12](https://arxiv.org/html/2605.11689#A3.F12)

Load Imbalance (§3.3).

<a id="note-slicing-s33"></a> **85** · [参考文献](#ref-2605.11689)

[Slicing and Dicing: Configuring Optimal Mixtures of Experts](https://arxiv.org/abs/2605.11689)

Margaret Li, Sneha Kudugunta, Danielle Rothermel et al. · 2026 · arXiv:2605.11689

[§3.3 Ablations](https://arxiv.org/html/2605.11689#S3.SS3)

> No setting clearly dominates at total expert count n≤128. However, with higher n, loss-free load balancing damages performance

> At large n, bias γ=1e-3 may result in overly coarse-grained adjustments. Thus, the bias γ requires tuning, especially at high n

<a id="note-lossfree-f3"></a> **86** · [参考文献](#ref-2408.15664)

[Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)

Lean Wang, Huazuo Gao, Chenggang Zhao et al. · 2024 · arXiv:2408.15664

Fig. 3 (MaxVio_batch over training steps, averaged over 100 steps, read off the plot)

<a id="note-zaya1-adamw"></a> **87** · [参考文献](#ref-src-zaya1-adamw)

Zyphra, 2026, <em>ZAYA1-8B Technical Report</em>, arXiv:2605.05365, §II-A2

"Our PID optimizer uses AdamW internally, where the error signal passed to the optimizer is the difference between the empirical routing probability distribution and the uniform distribution"; L56: top-1 routing.

<a id="note-moonlight-centered"></a> **88** · [参考文献](#ref-2502.16982)

[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)

Jingyuan Liu, Jianlin Su, Xingcheng Yao et al. · 2025 · arXiv:2502.16982

App. C

> $b_{i}=b_{i}+u\\times(\\text{sign}(e_{i})-\\text{sign}(e).\\text{mean}())$

> …in order to control the magnitude of the bias, while does not change the topk selection logic

<a id="note-trinity-centered"></a> **89**

Arcee AI, 2026, <em>Arcee Trinity Large Technical Report</em>, arXiv:2602.17004, §2.3

"For Trinity Mini and Trinity Nano, we used the standard formulation of auxiliary-loss-free load balancing (Wang et al., 2024a), with an additional re-centering of the expert bias updates"; eq. 22 subtracts the mean bias after each sign step.

<a id="note-ckpt-bias-means"></a> **90** · [参考文献](#ref-src-ckpt-bias-means)

Released weights, one tensor range-read per layer from each safetensors file, [DeepSeek-V3-Base](https://huggingface.co/deepseek-ai/DeepSeek-V3-Base)

`mlp.gate.e_score_correction_bias`, layers 3 to 60, per-layer mean from 2.23 (layer 59) to 8.04 (layer 48); [Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B), all 26 MoE layers, absolute mean at most 3e-5; [ZAYA1-8B](https://huggingface.co/Zyphra/ZAYA1-8B) `mlp.gate.balancing_biases`, the 16 experts of all 40 layers, absolute mean at most 9e-5; [LongCat-Flash-Chat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat) `mlp.router.e_score_correction_bias`, the 512 FFN experts of all 28 layers, mean from -0.0109 to -0.0055 (the 256 zero-computation slots are 0).

<a id="note-chang-cdb"></a> **91** · [参考文献](#ref-doc-4)

[Causal Routing Bias for Aux-Loss-Free MoE Training](https://jonathanc.net/blog/causal-routing-bias)

Jonathan Chang · blog

Jonathan Chang, <em>Causal Routing Bias for Aux-Loss-Free MoE Training</em> (blog), [jonathanc.net/blog/causal-routing-bias](https://jonathanc.net/blog/causal-routing-bias)

> Heuristic Causal Bias (CB)

> Causal Dual Bias (CDB)

<a id="note-dsvl2-bias"></a> **92** · [参考文献](#ref-src-dsvl2-bias)

Wu et al., 2024, <em>DeepSeek-V</em>, arXiv:2412.10302, §2

"we introduce a global bias term" for each expert "to cost-effectively improve load balancing between experts"; Table 1 (L67 to L68): sigmoid routing with expert correction bias for DeepSeek-VL2; Table 2 (L205): bias correction step 0.001 in its second training stage, on a mix of about 70% vision-language and 30% text-only data (L81).

<a id="note-kimivl-bias"></a> **93**

Kimi-VL-A3B-Instruct publisher [`config.json`](https://huggingface.co/moonshotai/Kimi-VL-A3B-Instruct/blob/main/config.json)

`topk_method: noaux_tc`, `scoring_func: sigmoid`; its weights hold one `mlp.gate.e_score_correction_bias` per layer for all tokens, and they differ from Moonlight-16B-A3B-Instruct's, the language model it starts from (layer 13: std 0.075 against 0.051), so the bias kept updating during Kimi-VL's training.

<a id="note-idbal-t1"></a> **94** · [参考文献](#ref-2609.39137)

[ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control](https://arxiv.org/abs/2609.39137)

Peng Jin, Zihan Qiu, Zekun Wang et al. · 2026 · arXiv:2609.39137

[Table 1](https://arxiv.org/html/2609.39137#S3.T1)

ID Balancing improves backbone load control while maintaining competitive LM loss.

<a id="note-k3-qb-why"></a> **64** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

§2.3.3

> …slow adaptation against load oscillation

> Maintaining balanced loads becomes more challenging as LatentMoE increases the routed expert pool to 896 per layer

<a id="note-su-qb"></a> **95** · [参考文献](#ref-src-su-qb)

Su Jianlin, kexue.fm post 11619, "MoE环游记：6、最优分配促均衡"

"也正是为此，我们称这个算法为“Quantile Balancing (QB)”。" (that is why we call this algorithm Quantile Balancing).

<a id="note-su-k3"></a> **96** · [参考文献](#ref-src-su-k3)

Su Jianlin, kexue.fm post 11848, "简单谈谈K3的MoE和Attention"

"跟上一代模型K2一样，K3同样采用Loss-Free的负载均衡方案，但之前所用的SignSGD式更新规则，在K3这么大的总Expert数下表现已经不大稳定了，所以我们引入了QB" (like K2, K3 balances without a loss, but the SignSGD-style rule used before was no longer stable at K3's expert count, so QB was introduced).

<a id="note-eqb-t1"></a> **97** · [参考文献](#ref-2609.28053)

[Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts](https://arxiv.org/abs/2609.28053)

Pit Neitemeier, Jiaze Li, Alessio Serra et al. · 2026 · arXiv:2609.28053

[Table 1](https://arxiv.org/html/2609.28053#S5.T1)

100B-token ablation.

<a id="note-eqb-lim"></a> **98** · [参考文献](#ref-2609.28053)

[Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts](https://arxiv.org/abs/2609.28053)

Pit Neitemeier, Jiaze Li, Alessio Serra et al. · 2026 · arXiv:2609.28053

[§6 Conclusion, Limitations](https://arxiv.org/html/2609.28053#S6.SS0.SSS0.Px1)

> Local MaxVio is a proxy for dispatch cost rather than measured EP throughput

<a id="note-idbal-f5"></a> **99** · [参考文献](#ref-2609.39137)

[ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control](https://arxiv.org/abs/2609.39137)

Peng Jin, Zihan Qiu, Zekun Wang et al. · 2026 · arXiv:2609.39137

[§3 ID Balancing](https://arxiv.org/html/2609.39137#S3.F5)

Figure 5: EMA smoothing reduces bias drift but slows load correction in Quantile Balancing.

> Why ID Balancing omits the proportional term

> …stronger smoothing reduces bias drift but weakens early load control

<a id="note-shape-dsv41"></a> **100** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

<a id="note-shape-glm53"></a> **101** · [参考文献](#ref-src-shape-glm53)

GLM-5.3 publisher [`config.json`](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

`n_routed_experts: 256`, `num_experts_per_tok: 8`, `moe_intermediate_size: 2048`, `n_shared_experts: 1`, `hidden_act: silu`; no activation-clipping limit specified.

<a id="note-shape-k3"></a> **102** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[§2.3 Stable LatentMoE](https://arxiv.org/html/2607.24653#S2.SS3)

<a id="note-shape-longcat"></a> **103** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§2.4 Model Information](https://arxiv.org/html/2509.01322#S2.SS4)

<a id="note-shape-mimo26"></a> **104** · [参考文献](#ref-src-shape-mimo26)

MiMo-V2.6-Pro-RL publisher [`config.json`](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Pro-RL/blob/main/config.json), text configuration

`n_routed_experts: 384`, `num_experts_per_tok: 8`, `moe_intermediate_size: 2048`, `n_shared_experts: null`, `hidden_act: silu`; no activation-clipping limit specified.

<a id="note-shape-nemotron-ultra"></a> **105** · [参考文献](#ref-src-shape-nemotron-ultra)

Nemotron 3 Ultra publisher [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4/blob/main/config.json)

`n_routed_experts: 512`, `num_experts_per_tok: 22`, `moe_intermediate_size: 5120`, `hidden_size: 8192`, `moe_latent_size: 2048`, `moe_shared_expert_intermediate_size: 10240`, `mlp_hidden_act: relu2`.

<a id="note-shape-qwen38"></a> **106** · [参考文献](#ref-src-shape-qwen38)

Qwen3.8-2.4T-A95B publisher [`config.json`](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json)

`num_experts: 512`, `num_experts_per_tok: 10`, `moe_intermediate_size: 2048`, `shared_expert_intermediate_size: 2048`, `hidden_act: silu`; no activation-clipping limit specified.

<a id="note-shape-step5"></a> **107** · [参考文献](#ref-src-shape-step5)

Step 5 Preview publisher [`config.json`](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16/blob/main/config.json), text configuration

`moe_num_experts: 352`, `moe_top_k: 8`, `moe_intermediate_size: 1536`, `share_expert_dim: 1536`; `swiglu_limits` and `swiglu_limits_shared` both set to 7.0 throughout.

<a id="note-liew-t6"></a> **108** · [参考文献](#ref-2601.08215)

[Towards Principled Design of Mixture-of-Experts Language Models under Memory and Inference Constraints](https://arxiv.org/abs/2601.08215)

Seng Pei Liew, Kenta Shinzato, Yuyang Dong · 2026 · arXiv:2601.08215

[Table 6](https://arxiv.org/html/2601.08215#A2.T6)

Detailed results for the granularity g ablation study with fixed total and active parameters.

<a id="note-cfg-granularity"></a> **109** · [参考文献](#ref-src-cfg-granularity)

Publisher configs (hidden size / routed expert width, experts / top-k)

gpt-oss-120b [`config.json`](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json) `hidden_size: 2880`, `intermediate_size: 2880`, `num_local_experts: 128`, `num_experts_per_tok: 4`; Trinity Large [`config.json`](https://huggingface.co/arcee-ai/Trinity-Large-Base/blob/b2a665b40e5d67b05fb164205cf63155f7958e2a/config.json) (Trinity-Large-Base) `hidden_size: 3072`, `moe_intermediate_size: 3072`, `num_experts: 256`, `num_experts_per_tok: 4`; Mistral Small 4 [`config.json`](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/blob/a11f36bebf709121056b1dbcc943d1c6afbe494d/config.json) `hidden_size: 4096`, `moe_intermediate_size: 2048`, `n_routed_experts: 128`, `num_experts_per_tok: 4`; Qwen3.5-35B-A3B [`config.json`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/59d61f3ce65a6d9863b86d2e96597125219dc754/config.json) `hidden_size: 2048`, `moe_intermediate_size: 512`, `num_experts: 256`, `num_experts_per_tok: 8`.

<a id="note-longcat-ngram-f2"></a> **110** · [参考文献](#ref-src-longcat-ngram-f2)

Liu et al. (Meituan LongCat), 2026, <em>Scaling Embeddings Outperforms Scaling Experts in Language Models</em>, arXiv:2601.21204, Fig. 2 and §3.2.1, 280M active parameters, 300B tokens

"at high sparsity levels, the benefits of N-gram Embedding become significantly more pronounced"; "the intersection point lies slightly above a ratio of 20. At this juncture, N-gram Embedding parameters constitute approximately 50% of the total parameter count (given that the base MoE model maintains a ratio of 12)"; "Allocate no more than 50% of the total parameter budget to N-gram Embedding." Tables added to the low-ratio base (about 3.8 times active, read off Fig. 2) stay above the experts line. English validation panel, exact path coordinates in the paper's Fig. 2 SVG (arXiv v2 source, `scaling-200M_pol_n.svg`): base 11.87, crossing 20.6, so tables hold (20.6 - 11.87) / 20.6 = 42% of the parameters there; the paper's own "slightly above 20" on a base of 12 gives about 40%. Training loss crosses at about 33 and Chinese validation at about 30. At 17.2 times active, the tables run reads 2.965 against 2.974 for more experts (Fig. 2 SVG coordinates), about 0.01 lower.

<a id="note-flashlite-ngram"></a> **111** · [参考文献](#ref-src-flashlite-ngram)

Liu et al. (Meituan LongCat), 2026, <em>Scaling Embeddings Outperforms Scaling Experts in Language Models</em>, arXiv:2601.21204, §6

LongCat-Flash-Lite "has 68.5 billion total parameters" and "includes 31.4B N-gram Embedding parameters, accounting for 46% of the total"; [`config.json`](https://huggingface.co/meituan-longcat/LongCat-Flash-Lite/blob/b62b68827ead0b7fef3ba98b57f18484acaaec06/config.json) `ngram_vocab_size_ratio: 78`, `vocab_size: 131072`, `hidden_size: 3072` (78 x 131,072 x 3,072 = 31.4B).

<a id="note-chinchilla-allocation"></a> **112** · [参考文献](#ref-2203.15556)

[Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch et al. · 2022 · arXiv:2203.15556

abstract and section 2

<a id="note-mosaic-f1"></a> **113** · [参考文献](#ref-2608.10605)

[Compute-Optimal Is Not Cluster-Optimal: Systems-Aware Scaling for Sparse Mixture-of-Experts](https://arxiv.org/abs/2608.10605)

Soumajyoti Sarkar, Yuxin Tang, Sheng Zha · 2026 · arXiv:2608.10605

[Figure 1](https://arxiv.org/html/2608.10605#S1.F1)

The systems-aware scaling motivation for MOSAIC.

> …sparser MoE models reach lower loss at any model-FLOPs budget with the optimal sparsity sitting at the boundary

> …is minimized at the interior sparsity S\*_cluster and is 0.031 nats lower than at S\* = S_max

<a id="note-step35-dead"></a> **114** · [参考文献](#ref-2602.10604)

[Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)

Ailin Huang, Ang Li, Aobo Kong et al. · 2026 · arXiv:2602.10604

§4.1.2

> …experts receiving negligible token dispatch for extended periods

> …expert collapse can also manifest as an \*expert-side\* pathology even when router dispatch remains stable, i.e., vanishing expert activations and stagnant or decaying expert parameter norms

<a id="note-latentmoe-alpha"></a> **115** · [参考文献](#ref-2601.18089)

[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)

Venmugil Elango, Nidhi Bhatia, Roger Waleffe et al. · 2026 · arXiv:2601.18089

<a id="note-latentmoe-t4"></a> **116** · [参考文献](#ref-2601.18089)

[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)

Venmugil Elango, Nidhi Bhatia, Roger Waleffe et al. · 2026 · arXiv:2601.18089

[Table 4](https://arxiv.org/html/2601.18089#S4.T4)

Accuracy comparisons of hybrid Mamba-Attention MoEs with and without LatentMoE.

<a id="note-mhlatent-t1"></a> **117** · [参考文献](#ref-2602.04870)

[Multi-Head LatentMoE and Head Parallel: Communication-Efficient and Deterministic MoE Parallelism](https://arxiv.org/abs/2602.04870)

Chenwei Cui, Rockwell Jackson, Benjamin Joseph Herrera et al. · 2026 · arXiv:2602.04870

[Table 1](https://arxiv.org/html/2602.04870#S4.T1)

Model performance comparison across feedforward designs.

<a id="note-cfg-latent"></a> **118** · [参考文献](#ref-src-cfg-latent)

Publisher configs

Nemotron 3 Super [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/config.json) `moe_latent_size: 1024` against `hidden_size: 4096`, `mlp_hidden_act: "relu2"`; Nemotron 3 Ultra [`config.json`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/blob/77df655d5e9f8362164ed14dd8b48f8bce657498/config.json) `moe_latent_size: 2048` against `hidden_size: 8192`, `mlp_hidden_act: "relu2"`; Kimi K3 [`config.json`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json) `routed_expert_hidden_size: 3584` against `hidden_size: 7168`, with `latent_moe_use_norm: true`.

<a id="note-latentmoe-t5"></a> **119** · [参考文献](#ref-2601.18089)

[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)

Venmugil Elango, Nidhi Bhatia, Roger Waleffe et al. · 2026 · arXiv:2601.18089

[Table 5](https://arxiv.org/html/2601.18089#S4.T5)

Comparison of LatentMoE and Standard MoE performance metrics.

<a id="note-latentmoe-opt"></a> **120** · [参考文献](#ref-2601.18089)

[LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts](https://arxiv.org/abs/2601.18089)

Venmugil Elango, Nidhi Bhatia, Roger Waleffe et al. · 2026 · arXiv:2601.18089

[§4.3 Inference Performance](https://arxiv.org/html/2601.18089#S4.SS3)

> …separate CUDA streams for routed and shared experts

> …ensure that inner dimensions remain large enough ... avoid SM-bound workloads

<a id="note-k3-latent"></a> **102** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[§2.3 Stable LatentMoE](https://arxiv.org/html/2607.24653#S2.SS3)

> This ill-conditioned structure, combined with the 2.8-trillion-parameter scale, produces exploding internal activations in the routed branch

> …to suppress activation explosion

<a id="note-cfg-k3"></a> **121** · [参考文献](#ref-src-cfg-k3)

Kimi K3 [`config.json`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/config.json)

`latent_moe_use_norm: true`, `routed_scaling_factor: 1.0`, `activation_situ_beta 4.0`, `activation_situ_linear_beta 25.0`.

<a id="note-dsmoe-shared-purpose"></a> **122** · [参考文献](#ref-2401.06066)

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)

Damai Dai, Chengqi Deng, Chenggang Zhao et al. · 2024 · arXiv:2401.06066

<a id="note-dsmoe-f3"></a> **123** · [参考文献](#ref-2401.06066)

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)

Damai Dai, Chengqi Deng, Chenggang Zhao et al. · 2024 · arXiv:2401.06066

[§4.4 Ablation Studies, Shared Expert Isolation](https://arxiv.org/html/2401.06066#S4.F3)

Figure 3: Ablation studies for DeepSeekMoE.

> …the intentional isolation of a shared expert yields improved performance across a majority of benchmarks

<a id="note-qwen3-moe"></a> **124** · [参考文献](#ref-2505.09388)

[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

An Yang, Anfeng Li, Baosong Yang et al. · 2025 · arXiv:2505.09388

[§2 Architecture](https://arxiv.org/html/2505.09388#S2)

> …the Qwen3-MoE design excludes shared experts

<a id="note-cfg-qwen3next"></a> **125** · [参考文献](#ref-src-cfg-qwen3next)

`Qwen/Qwen3-Next-80B-A3B-Instruct` [`config.json`](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/config.json)

`shared_expert_intermediate_size: 512`, `model_type: qwen3_next`; its `shared_expert_gate` output goes through `F.sigmoid` in transformers ([`modeling_qwen3_next.py#L854`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L854)). The same config has `norm_topk_prob: true`, so the routed weights sum to 1 and the gated shared expert takes sigmoid/(1 + sigmoid), below 50%, of the output weight.

<a id="note-cfg-qwen35"></a> **126** · [参考文献](#ref-src-cfg-qwen35)

Qwen3.5-397B [`config.json`](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/8472618112abcbd45acbcdc58436aff4233c23f7/config.json)

`shared_expert_intermediate_size: 1024`; transformers [`modular_qwen3_5_moe.py#L196`](https://github.com/huggingface/transformers/blob/ff704ffd47d800e31b31f2f81a5a2952fb0fbf71/src/transformers/models/qwen3_5_moe/modular_qwen3_5_moe.py#L196) subclasses `Qwen3NextSparseMoeBlock`.

<a id="note-pangu-ultra-f2"></a> **127** · [参考文献](#ref-2505.04519)

[Pangu Ultra MoE: How to Train Your Big MoE on Ascend NPUs](https://arxiv.org/abs/2505.04519)

Yehui Tang, Yichun Yin, Yaoyuan Wang et al. · 2025 · arXiv:2505.04519

[Figure 2](https://arxiv.org/html/2505.04519#S2.F2)

Shared expert ablation.

<a id="note-et-t8"></a> **128**

[Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing](https://arxiv.org/abs/2603.11535)

Hanchi Sun, Yixin Liu, Yonghui Wu et al. · 2026 · arXiv:2603.11535

[Table 8](https://arxiv.org/html/2603.11535#A5.T8)

Ablation on the shared expert mechanism.

<a id="note-olmoe-f6"></a> **129** · [参考文献](#ref-2409.02060)

[OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)

Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld et al. · 2024 · arXiv:2409.02060

[§4.1.3 Shared Experts](https://arxiv.org/html/2409.02060#S4.F6)

Figure 6: Shared experts.

> …sharing an expert performs slightly worse

<a id="note-slicing-shared"></a> **130**

[Slicing and Dicing: Configuring Optimal Mixtures of Experts](https://arxiv.org/abs/2605.11689)

Margaret Li, Sneha Kudugunta, Danielle Rothermel et al. · 2026 · arXiv:2605.11689

[§3.2 Additional Expert Configurations: Generalists and Heterogeneity, Generalists do not improve performance](https://arxiv.org/html/2605.11689#S3.SS2.SSS0.Px2)

> …comparable to or slightly degraded

<a id="note-mellum2-shared"></a> **131** · [参考文献](#ref-2605.31268)

[Mellum2 Technical Report](https://arxiv.org/abs/2605.31268)

Marko Kojic, Ivan Bondyrev, Aral de Moor et al. · 2026 · arXiv:2605.31268

[Appendix A Architecture Exploration Details, A.2  MoE Architecture Exploration](https://arxiv.org/html/2605.31268#A1.SS2)

> Adding a shared expert (always active in addition to the routed top-k) yielded no measurable quality gain at our scale and consistently hurt inference performance because of the extra always-on FFN compute per token.

<a id="note-grok2-parallel"></a> **132** · [参考文献](#ref-src-grok2-parallel)

Grok 2, [`config.json`](https://huggingface.co/xai-org/grok-2/blob/main/config.json)

a dense MLP runs alongside the MoE, and their outputs are combined with a factor of 1/√2. `Grok1MoE` builds its router with `TopK(..., renormalize=False)`, so the top-2 softmax weights sum to less than 1 while the dense MLP keeps weight 1.

<a id="note-cfg-glm45air"></a> **133** · [参考文献](#ref-src-cfg-glm45air)

`zai-org/GLM-4.5-Air` [`config.json`](https://huggingface.co/zai-org/GLM-4.5-Air/blob/a24ceef6ce4f3536971efe9b778bdaa1bab18daa/config.json)

`n_shared_experts: 1`, `norm_topk_prob: true`, `routed_scaling_factor: 1.0`.

<a id="note-cfg-mistral-large3"></a> **134**

`mistralai/Mistral-Large-3-675B-Instruct-2512` [`params.json`](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/383ffea2c7d60dfd44ca960e8e691709d4fdb9cd/params.json)

`moe.num_shared_experts: 1`, `moe.routed_scale: 1.0`; vLLM maps it onto DeepSeek-V3's MoE with `norm_topk_prob = True` ([`configs/mistral.py#L285-L306`](https://github.com/vllm-project/vllm/blob/d881812500b49bc77c8e1106664c75ffee16958e/vllm/transformers_utils/configs/mistral.py#L285-L306)).

<a id="note-shared-glm53"></a> **135** · [参考文献](#ref-2602.15763)

[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)

GLM-5-Team, Aohan Zeng, Xin Lv et al. · 2026 · arXiv:2602.15763

[Appendix A Hyper-Parameters](https://arxiv.org/html/2602.15763#A1)

<a id="note-shared-k3"></a> **136**

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[Figure 2](https://arxiv.org/html/2607.24653#S2.F2)

The Kimi K3 architecture, organized around token, channel, and layer mixing, with a native vision pathway at the input.

<a id="note-shared-dsv41"></a> **137**

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

architecture and model hyperparameters

<a id="note-shared-mimo26"></a> **138** · [参考文献](#ref-2610.11959)

[MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959)

Xiaomi LLM-Core Team, Zongming Qiao, Ziyue Hua et al. · 2026 · arXiv:2610.11959

text backbone architecture

<a id="note-longcat-budget"></a> **139** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§2.1 Zero-Computation Experts](https://arxiv.org/html/2509.01322#S2.SS1)

<a id="note-longcat-f3c"></a> **140** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

Fig. 3c and §2.1.1

> The standard deviation of activated FFN experts grows to 3

> …the standard deviation persisted at a relatively high level

<a id="note-modse-f2"></a> **141** · [参考文献](#ref-2409.12210)

[Mixture of Diverse Size Experts](https://arxiv.org/abs/2409.12210)

Manxi Sun, Wei Liu, Jian Luan et al. · 2024 · arXiv:2409.12210

[Figure 2](https://arxiv.org/html/2409.12210#S4.F2)

Training and validation loss curves for the 300M\\times 8 and 700M\\times 8 models, with cross-entropy loss values indicated on the curves.

<a id="note-cfg-mixtral"></a> **142** · [参考文献](#ref-src-cfg-mixtral)

`mistralai/Mixtral-8x7B-v0.1` [`config.json`](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/config.json)

`num_local_experts: 8`, `num_experts_per_tok: 2`, one expert width (`intermediate_size: 14336`).

<a id="note-longcat-f3a"></a> **143** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[Figure 3](https://arxiv.org/html/2509.01322#S2.F3)

(a) Validation loss curve comparing models with/without zero-computation experts under matched computation budgets.

> The baseline (top-k=8, blue) activates fixed 6B parameters per token, while the zero-expert variant (top-k=12, orange) dynamically activates 4.2B-7.0B parameters but maintains 8 FFN experts expectation (with fluctuation less than 1%). The consistent loss reduction demonstrates the efficacy of zero-computation experts.

<a id="note-hmoe-3b"></a> **144**

[HMoE: Heterogeneous Mixture of Experts for Language Modeling](https://arxiv.org/abs/2408.10681)

An Wang, Xingwu Sun, Ruobing Xie et al. · 2024 · arXiv:2408.10681

<a id="note-slicing-pools"></a> **145** · [参考文献](#ref-2605.11689)

[Slicing and Dicing: Configuring Optimal Mixtures of Experts](https://arxiv.org/abs/2605.11689)

Margaret Li, Sneha Kudugunta, Danielle Rothermel et al. · 2026 · arXiv:2605.11689

> …one router per pool

<a id="note-grove-infer"></a> **146** · [参考文献](#ref-2508.07785)

[Grove MoE: Towards Efficient and Superior MoE LLMs with Adjugate Experts](https://arxiv.org/abs/2508.07785)

Haoyuan Wu, Haoxing Chen, Xiaodong Chen et al. · 2025 · arXiv:2508.07785

<a id="note-cfg-swiglu"></a> **147** · [参考文献](#ref-src-cfg-swiglu)

`hidden_act: silu` with gated experts in [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/config.json)

<a id="note-powlu-t2"></a> **148** · [参考文献](#ref-2605.25704)

[PowLU: An Activation Function for Stable Pre-Training of LLMs](https://arxiv.org/abs/2605.25704)

Peijie Jiang, Yuqi Feng, Cunyin Peng et al. · 2026 · arXiv:2605.25704

[Table 2](https://arxiv.org/html/2605.25704#S4.T2)

Comparisons among SwiGLU, SwiGLU-Clip, and PowLU activation functions.

<a id="note-powlu-f4"></a> **149** · [参考文献](#ref-2605.25704)

[PowLU: An Activation Function for Stable Pre-Training of LLMs](https://arxiv.org/abs/2605.25704)

Peijie Jiang, Yuqi Feng, Cunyin Peng et al. · 2026 · arXiv:2605.25704

[§4.3.1 Loss Spike Analysis](https://arxiv.org/html/2605.25704#S4.F4)

Figure 4: Visualization of the training loss curves of large-scale LLMs with SwiGLU, SwiGLU-Clip, or PowLU activation functions.

> …delayed the timing of loss spikes compared to the SwiGLU baseline with FP8 training ... but it also suffers from the loss spike around training step 77,000

<a id="note-kexaone-peak"></a> **150** · [参考文献](#ref-src-kexaone-peak)

LG AI Research, 2026, <em>K-EXAONE 2.0 Technical Report</em>, arXiv:2608.04505, §2.2 Training stability

"with the clamp disabled at inference, the peak SwiGLU activation grows monotonically with depth and reaches 6862 at the last layer, while the clamp holds it at silu(τ)·τ = 48.96" (its clamp is 7).

<a id="note-polynorm-t2"></a> **151** · [参考文献](#ref-2411.03884)

[Polynomial Composition Activations: Unleashing the Dynamics of Large Language Models](https://arxiv.org/abs/2411.03884)

Zhijian Zhuo, Ya Wang, Yutao Zeng et al. · 2024 · arXiv:2411.03884

[Table 2](https://arxiv.org/html/2411.03884#S4.T2)

Validation losses of MoE models with different activation functions.

<a id="note-motif3-f6a"></a> **152** · [参考文献](#ref-2608.09119)

[Motif 3: Technical Report](https://arxiv.org/abs/2608.09119)

Junghwan Lim, Joon Son Chung, Sungmin Lee et al. · 2026 · arXiv:2608.09119

[Figure 6](https://arxiv.org/html/2608.09119#S4.F6)

MoE component training comparisons from controlled experiments using models with approximately 10 billion parameters.

<a id="note-k3-appb"></a> **153** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[Appendix B Details of Sigmoid Tanh Unit GLU](https://arxiv.org/html/2607.24653#A2)

> …better training behavior

<a id="note-dsv41-activation"></a> **154** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

model hyperparameters

<a id="note-cfg-clamp10"></a> **155** · [参考文献](#ref-src-cfg-clamp10)

`swiglu_limit: 10` in [`ai-sage/GigaChat3.5-432B-A28B`](https://huggingface.co/ai-sage/GigaChat3.5-432B-A28B/blob/d10dcaeccb04ca3186fdfa3bb3874b4474e6b41b/config.json)

<a id="note-step35-ratio"></a> **156** · [参考文献](#ref-2602.10604)

[Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)

Ailin Huang, Ang Li, Aobo Kong et al. · 2026 · arXiv:2602.10604

<a id="note-step5-activation"></a> **107** · [参考文献](#ref-src-shape-step5)

Step 5 Preview publisher [`config.json`](https://huggingface.co/stepfun-ai/Step-5-Preview-BF16/blob/main/config.json), text configuration

`swiglu_limits` and `swiglu_limits_shared` both specify 7.0 across layers.

<a id="note-layout-dsv3"></a> **157** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2 Architecture](https://arxiv.org/html/2412.19437#S2)

<a id="note-layout-dsv41"></a> **158** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

[§2 Architecture](https://arxiv.org/html/2609.19969#S2)

<a id="note-layout-glm53"></a> **101** · [参考文献](#ref-src-shape-glm53)

GLM-5.3 publisher [`config.json`](https://huggingface.co/zai-org/GLM-5.3/blob/main/config.json)

`num_hidden_layers: 78`, `first_k_dense_replace: 3`, `moe_layer_freq: 1`.

<a id="note-layout-k3"></a> **159** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[§2 Model Architecture](https://arxiv.org/html/2607.24653#S2)

<a id="note-cfg-maverick"></a> **160** · [参考文献](#ref-src-cfg-maverick)

`unsloth/Llama-4-Maverick-17B-128E-Instruct` [`config.json`](https://huggingface.co/unsloth/Llama-4-Maverick-17B-128E-Instruct/blob/86c5ecb6f2fbddf604c60120125fb202e09f2556/config.json), `text_config`

`interleave_moe_layer_step` 2, `moe_layers` \[1, 3, ..., 47\], 48 layers, so layer 0 is dense.

<a id="note-layout-longcat"></a> **161** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§2 Architecture](https://arxiv.org/html/2509.01322#S2.F2)

Figure 2: The architecture adopted in LongCat-Flash.

<a id="note-layout-mimo26"></a> **138** · [参考文献](#ref-2610.11959)

[MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement](https://arxiv.org/abs/2610.11959)

Xiaomi LLM-Core Team, Zongming Qiao, Ziyue Hua et al. · 2026 · arXiv:2610.11959

text backbone architecture

<a id="note-cfg-moe-every"></a> **162** · [参考文献](#ref-src-cfg-moe-every)

An MoE in every layer, [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json)

`decoder_sparse_step: 1`, `mlp_only_layers: []`; [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json) (36 layers, each with 128 experts); [MiniMax-M2](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/04312f0cfbdeefb912575595b7c045512a29293c/config.json), whose transformers `MiniMaxM2DecoderLayer` builds a sparse MoE block in every layer; [Llama 4 Scout](https://huggingface.co/unsloth/Llama-4-Scout-17B-16E-Instruct/blob/afd8e498c87bda51c7ea8ec68ea2f7c066e6340b/config.json) `interleave_moe_layer_step: 1`.

<a id="note-dsv3-dense"></a> **163** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§4.2 Hyper-Parameters, Model Hyper-Parameters](https://arxiv.org/html/2412.19437#S4.SS2.SSS0.Px1)

> We substitute all FFNs except for the first three layers with MoE layers

<a id="note-ling-el"></a> **164** · [参考文献](#ref-2507.17702)

[Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models](https://arxiv.org/abs/2507.17702)

Changxin Tian, Kunlong Chen, Jia Liu et al. · 2025 · arXiv:2507.17702

[§4.1.4 Other Configurations of MoE Architecture](https://arxiv.org/html/2507.17702#S4.SS1.SSS4)

> 60-layer models with the first 1-3 layers set dense ... efficiency leverage close to 1 within a FLOPs budget of up to 3e20

<a id="note-dsmoe-early"></a> **165** · [参考文献](#ref-2401.06066)

[DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](https://arxiv.org/abs/2401.06066)

Damai Dai, Chengqi Deng, Chenggang Zhao et al. · 2024 · arXiv:2401.06066

[§5.1.2 Hyper-Parameters, Model Settings](https://arxiv.org/html/2401.06066#S5.SS1.SSS2.Px1)

> …load balance status converges especially slower for the first layer

<a id="note-ling-early"></a> **166** · [参考文献](#ref-2507.17702)

[Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models](https://arxiv.org/abs/2507.17702)

Changxin Tian, Kunlong Chen, Jia Liu et al. · 2025 · arXiv:2507.17702

[Appendix D Additional Experiments, Arrangement of MoE and Dense Layers](https://arxiv.org/html/2507.17702#A4.SS0.SSS0.Px2)

> …mitigates routing imbalances in the early layers

<a id="note-nucleus-dense"></a> **167** · [参考文献](#ref-2604.12163)

[Nucleus-Image: Sparse MoE for Image Generation](https://arxiv.org/abs/2604.12163)

Chandan Akiti, Ajay Modukuri, Murali Nandan Nagarapu et al. · 2026 · arXiv:2604.12163

[§3.5 Architectural Choices for Training Stability](https://arxiv.org/html/2604.12163#S3.SS5)

> The first three transformer layers (indices 0, 1, 2) use dense ... without dense initial layers ... leading to divergence

<a id="note-solar-early"></a> **168** · [参考文献](#ref-2601.07022)

[Solar Open Technical Report](https://arxiv.org/abs/2601.07022)

Sungrae Park, Sanghoon Kim, Jungho Cho et al. · 2026 · arXiv:2601.07022

[§2.2 Mixture-of-Experts Architecture, Architectural Design Process](https://arxiv.org/html/2601.07022#S2.SS2.SSS0.Px1)

> …we follow gpt-oss-120b in using MoE layers throughout

> …early layers consistently exhibit severe imbalance ... introducing load balancing loss resolves this issue

<a id="note-ernie5-first"></a> **169** · [参考文献](#ref-2602.04705)

[ERNIE 5.0 Technical Report](https://arxiv.org/abs/2602.04705)

Haifeng Wang, Hua Wu, Tian Wu et al. · 2026 · arXiv:2602.04705

[§6.4.1 Modality-Agnostic Expert Routing, Perspective of Load Balancing](https://arxiv.org/html/2602.04705#S6.SS4.SSS1.Px3)

> …consistently high and stable ... across almost all layers

> …the first layer does not show severe imbalance, contradicting the common assumption that early MoE layers require dense designs

<a id="note-parallel-block"></a> **170** · [参考文献](#ref-src-parallel-block)

[`CohereLabs/North-Mini-Code-1.0`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0/blob/d11e61a842617a22dc328552fa5bb86231ee4f37/config.json)

`x = x + l_attn + l_mlp`, with both read from `layer_norm(x)`.

<a id="note-longcat-scmoe"></a> **171** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

> …allows the dense FFN from the preceding block to execute in parallel with the dispatch/combine communication of the current MoE layer

> …allows the computation of the preceding block to be fully parallel with its dispatch and combine communication phases

<a id="note-scmoe-pos"></a> **172** · [参考文献](#ref-2404.05019)

[Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts](https://arxiv.org/abs/2404.05019)

Weilin Cai, Juyong Jiang, Le Qin et al. · 2024 · arXiv:2404.05019

§3.1

> …output, intermediate, and input

> …we favor selecting 'Pos-2' for practical development

<a id="note-scmoe-t2"></a> **173** · [参考文献](#ref-2404.05019)

[Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts](https://arxiv.org/abs/2404.05019)

Weilin Cai, Juyong Jiang, Le Qin et al. · 2024 · arXiv:2404.05019

[Table 2](https://arxiv.org/html/2404.05019#S4.T2)

Comparison of zero-shot evaluation and end-to-end speedup of training and inference (one iteration) for the pre-trained GPT2-MoE and LLaMA2-MoE models with various architectures in the 8\\timesA800-NVLink…

<a id="note-longcat-shortcut"></a> **174** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§2.1.2 Load Balance Control](https://arxiv.org/html/2509.01322#S2.SS1.SSS2)

> …virtually indistinguishable

<a id="note-instella-t13"></a> **175** · [参考文献](#ref-2609.00791)

[Instella-MoE Technical Report](https://arxiv.org/abs/2609.00791)

Jiang Liu, Sudhanshu Ranjan, Prakamya Mishra et al. · 2026 · arXiv:2609.00791

[Table 13](https://arxiv.org/html/2609.00791#S3.T13)

Architecture ablation.

<a id="note-farskip-t3"></a> **176**

[FarSkip-Collective: Unhobbling Blocking Communication in Mixture of Experts Models](https://arxiv.org/abs/2511.11505)

Yonatan Dukler, Guihong Li, Deval Shah et al. · 2025 · arXiv:2511.11505

[§5.1 Model Capabilities](https://arxiv.org/html/2511.11505#S5.T3)

Table 3: Pretraining model performance of Regular and FarSkip-Collective MoE using DS-V2-Lite architecture (16B) trained on 200B tokens.

> …on par performance with 0.3% gap

<a id="note-instella-tput"></a> **177** · [参考文献](#ref-2609.00791)

[Instella-MoE Technical Report](https://arxiv.org/abs/2609.00791)

Jiang Liu, Sudhanshu Ranjan, Prakamya Mishra et al. · 2026 · arXiv:2609.00791

[§3.4 Training Efficiency](https://arxiv.org/html/2609.00791#S3.SS4)

> 12.7% pre-training throughput improvement

<a id="note-longcat-overlap"></a> **178** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§5.3 Distributed Strategy for Large-scale Training](https://arxiv.org/html/2509.01322#S5.SS3)

> …each comprising 32 accelerators

> …decreases from 25.3% to 8.4% with ScMoE architecture

<a id="note-shazeer-collapse"></a> **179** · [参考文献](#ref-1701.06538)

[Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)

Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz et al. · 2017 · arXiv:1701.06538

[§4 Balancing Expert Utilization](https://arxiv.org/html/1701.06538#S4)

> …the gating network tends to converge to a state where it always produces large weights for the same few experts. This imbalance is self-reinforcing, as the favored experts are trained more rapidly and thus are selected even more

<a id="note-train-dsv3"></a> **163** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§4.2 Hyper-Parameters](https://arxiv.org/html/2412.19437#S4.SS2)

> …we maintain the original precision (e.g., BF16 or FP32) for the following components: the embedding module, the output head, MoE gating modules, normalization operators, and attention operators

> …ensure stable training dynamics

<a id="note-train-dsv41"></a> **180** · [参考文献](#ref-2609.19969)

[DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](https://arxiv.org/abs/2609.19969)

DeepSeek-AI, Anyi Xu, B. Li et al. · 2026 · arXiv:2609.19969

[§2.1 Overview](https://arxiv.org/html/2609.19969#S2.SS1)

> SwiGLU activation function with clamping (OpenAI, 2025) at a threshold of 10

<a id="note-train-k3"></a> **181** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

[§2.3 Stable LatentMoE](https://arxiv.org/html/2607.24653#S2.SS3)

> …we keep the attention output in FP32 during training

> …language and vision are jointly optimized from the start of training, rather than grafting a vision encoder onto a pre-trained language model

<a id="note-train-longcat"></a> **182** · [参考文献](#ref-2509.01322)

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

§2.3.4 and §3.3 to §3.4

> …we adopt ε=1e-16

> Adam LR Full Align

<a id="note-train-step35"></a> **183** · [参考文献](#ref-2602.10604)

[Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters](https://arxiv.org/abs/2602.10604)

Ailin Huang, Ang Li, Aobo Kong et al. · 2026 · arXiv:2602.10604

[§4.1 Training Stability](https://arxiv.org/html/2602.10604#S4.SS1)

> This observation leads us to prefer activation clipping over weight clipping

<a id="note-sparse-upcycle-lr"></a> **184** · [参考文献](#ref-2212.05055)

[Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)

Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp et al. · 2022 · arXiv:2212.05055

[Appendix A Training and evaluation details, A.1.1 Language](https://arxiv.org/html/2212.05055#A1.SS1.SSS1)

> …continuing the inverse square root learning rate schedule where the dense checkpoint left off

<a id="note-sparse-upcycle-opt"></a> **185** · [参考文献](#ref-2212.05055)

[Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)

Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp et al. · 2022 · arXiv:2212.05055

[§3.1 Design Decisions](https://arxiv.org/html/2212.05055#S3.SS1)

> …gives a performance boost for vision models

> We did not, however, see any improvement from reusing the dense model optimizer state in our language experiments

<a id="note-olmoe-upcycle"></a> **186** · [参考文献](#ref-2409.02060)

[OLMoE: Open Mixture-of-Experts Language Models](https://arxiv.org/abs/2409.02060)

Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld et al. · 2024 · arXiv:2409.02060

[§4.1.5 Sparse Upcycling](https://arxiv.org/html/2409.02060#S4.SS1.SSS5)

> …only requires 25% of the compute budget of the original dense model to catch up

> …after 500B tokens

<a id="note-sparse-upcycle"></a> **187** · [参考文献](#ref-2212.05055)

[Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055)

Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp et al. · 2022 · arXiv:2212.05055

[§4.2.1 Core results](https://arxiv.org/html/2212.05055#S4.SS2.SSS1)

> …requires about 120% of the original dense checkpoint's computation budget to catch up

<a id="note-expup-copy"></a> **188** · [参考文献](#ref-src-expup-copy)

Expert Upcycling, 2026, arXiv:2604.19835, Definition 3.1

"copy the parameters of expert e exactly r_e times", "Copy the router weight vector of source expert e to each of its r_e replicas"; Table 3: the 10-layer interleaved MoE grows from 32 to 64 experts, top-2.

<a id="note-kexaone-grow"></a> **189** · [参考文献](#ref-src-kexaone-grow)

LG AI Research, 2026, <em>K-EXAONE 2.0 Technical Report</em>, arXiv:2608.04505, §2.2

width up-scaling "128 → 256 experts"; "Each expert is duplicated together with its router row", and "Duplication alone leaves the two copies exactly tied", so "we therefore add a random rotation noise to the duplicated experts".

<a id="note-expup-drop"></a> **190** · [参考文献](#ref-src-expup-drop)

Expert Upcycling, arXiv:2604.19835, App. D, Tables 9 and 11

Drop Upcycle, "Re-initialize a fraction of weight-matrix columns while keeping the remainder from the original expert", run at drop 0.3, 0.5 and 0.7 in the 32 to 64 growth (moderate, Xavier, drop 0.5: 2.77125 against 2.76858 for the copy).

<a id="note-dropup-r"></a> **191**

Nakamura et al., 2025, <em>Drop-Upcycling</em>, arXiv:2502.19261, §5

"a re-initialization ratio of 0.5 yielded the best results for both models" (8×152M and 8×1.5B, dense to MoE).

<a id="note-emo-init"></a> **192** · [参考文献](#ref-src-emo-init)

EMO, 2026, arXiv:2605.13247, §3.3

"we use Gaussian initialization for new experts and router weights, and reset all router biases to zero"; L226: five stages, 8 → 16 → 32 → 64 → 128 experts.

<a id="note-dsv3-adamw"></a> **163** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

§4.2

> We employ the AdamW optimizer ... with hyper-parameters set to β1 = 0.9, β2 = 0.95, and weight_decay = 0.1

<a id="note-dsv4-muon"></a> **193** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§2.4 Muon Optimizer, Basic Configurations](https://arxiv.org/html/2606.19348#S2.SS4.SSS0.Px1)

> For MoE parameters, we optimize each expert independently

> We maintain the AdamW optimizer for the embedding module, the prediction head module, the static biases and gating factors of mHC modules, and the weights of all RMSNorm modules. All other modules are updated with Muon

<a id="note-moonlight-t4"></a> **194** · [参考文献](#ref-2502.16982)

[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)

Jingyuan Liu, Jianlin Su, Xingcheng Yao et al. · 2025 · arXiv:2502.16982

[§3.3 Pretraining with Muon, Performance](https://arxiv.org/html/2502.16982#S3.T4)

Table 4: Comparison of different models at around 1.2T tokens.

> Comparison of different models at around 1.2T tokens

> Moonlight performs significantly better than Moonlight-A

<a id="note-qwen38-router"></a> **195** · [参考文献](#ref-2608.30320)

[On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320)

Zihan Qiu, Zekun Wang, Xiao Li et al. · 2026 · arXiv:2608.30320

[§3.1 Optimizer](https://arxiv.org/html/2608.30320#S3.SS1)

> For the MoE router, we observe that Muon exacerbates early-training fluctuations and destabilizes the router ... Therefore, we use AdamW for the router.

<a id="note-symcompat-router"></a> **196** · [参考文献](#ref-2605.18106)

[Symmetry-Compatible Principle for Optimizer Design: Embeddings, LM Heads, SwiGLU MLPs, and MoE Routers](https://arxiv.org/abs/2605.18106)

Tim Tsz-Kit Lau, Weijie Su · 2026 · arXiv:2605.18106

[§4.3 OLMoE-1B-7B-Style Pre-Training](https://arxiv.org/html/2605.18106#S4.SS3)

<a id="note-laguna-collapse"></a> **197** · [参考文献](#ref-2605.27605)

[Laguna M.1/XS.2 Technical Report](https://arxiv.org/abs/2605.27605)

Julien Abadji, Marah Abdin, Connor Adams et al. · 2026 · arXiv:2605.27605

> Expert Collapse

> Muon without this rescaling and with standard weight decay coefficients caused expert collapse beginning at around 450B tokens into training and propagating layer-by-layer through the first three MoE layers until the training diverged

<a id="note-mellum2-muon"></a> **198** · [参考文献](#ref-2605.31268)

[Mellum2 Technical Report](https://arxiv.org/abs/2605.31268)

Marko Kojic, Ivan Bondyrev, Aral de Moor et al. · 2026 · arXiv:2605.31268

[§3.4.1 Optimizer](https://arxiv.org/html/2605.31268#S3.SS4.SSS1)

> Megatron defaults (extra scale factor 1.0) and the Moonlight setup (extra scale factor 0.2)

> On the dense 7B architecture ... Megatron defaults caused immediate divergence ... We selected the Moonlight configuration

<a id="note-dsv3-mtp"></a> **199** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.2 Multi-Token Prediction, MTP Training Objective](https://arxiv.org/html/2412.19437#S2.SS2.SSS0.Px2)

> …an additional training objective

> …consistently enhances the model performance on most of the evaluation benchmarks

<a id="note-mellum2-mtp"></a> **200** · [参考文献](#ref-2605.31268)

[Mellum2 Technical Report](https://arxiv.org/abs/2605.31268)

Marko Kojic, Ivan Bondyrev, Aral de Moor et al. · 2026 · arXiv:2605.31268

[§2.1.5 Multi-Token Prediction](https://arxiv.org/html/2605.31268#S2.SS1.SSS5)

> In ablation studies involving a 14B MoE model trained on 105B data tokens, MTP yielded significant benchmark improvements at a cost of only 7% additional training time.

> …is trained with a scaled loss (α=0.1)

<a id="note-ling2-mtp"></a> **201** · [参考文献](#ref-2510.22115)

[Every Activation Boosted: Scaling General Reasoner to 1 Trillion Open Language Foundation](https://arxiv.org/abs/2510.22115)

Ling Team, Ang Li, Ben Liu et al. · 2025 · arXiv:2510.22115

[§5.2 Heterogeneous Fine-grained Pipeline Parallelism](https://arxiv.org/html/2510.22115#S5.SS2)

> …the computation cost of a MTP layer is approximately 1.7x that of a standard MoE layer. Based on this observation, we progressively refined the PP partition strategy, ultimately achieving a 40% relative end-to-end improvement

<a id="note-dsv3-mtp-lambda"></a> **163** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§4.2 Hyper-Parameters, Training Hyper-Parameters](https://arxiv.org/html/2412.19437#S4.SS2.SSS0.Px2)

> The MTP loss weight λ is set to 0.3 for the first 10T tokens, and to 0.1 for the remaining 4.8T tokens.

<a id="note-qwen38-spike"></a> **202** · [参考文献](#ref-2608.30320)

[On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](https://arxiv.org/abs/2608.30320)

Zihan Qiu, Zekun Wang, Xiao Li et al. · 2026 · arXiv:2608.30320

> …no run exhibits a single step where the loss exceeds its local median by more than 0.1

<a id="note-systems-dsv3"></a> **203** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

<a id="note-systems-dsv4"></a> **204** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§2.1 Designs Inherited from DeepSeek-V3](https://arxiv.org/html/2606.19348#S2.SS1)

<a id="note-systems-k3"></a> **205** · [参考文献](#ref-2607.24653)

[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)

Kimi Team, Tongtong Bai, Yifan Bai et al. · 2026 · arXiv:2607.24653

distributed optimizer discussion

<a id="note-hub-kimi-k3-route"></a> **206** · [参考文献](#ref-src-hub-kimi-k3-route)

Kimi K3's repo code, [`modeling_kimi_linear.py#L724`](https://huggingface.co/moonshotai/Kimi-K3/blob/f831ab66814297da540d832a5235f8e904f29d06/modeling_kimi_linear.py#L724)

The gate never reads the config's `use_grouped_topk: true`.

<a id="note-systems-longcat"></a> **207**

[LongCat-Flash Technical Report](https://arxiv.org/abs/2509.01322)

Meituan LongCat Team, Bayan, Bei Li et al. · 2025 · arXiv:2509.01322

[§3.4 Long Context Extension](https://arxiv.org/html/2509.01322#S3.SS4)

<a id="note-mcore-s437"></a> **208** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§4.3.7 Full CUDA Graphs Coverage for Dropless MoE via Sync-Free Kernels, ECHO, and Paged Stashing](https://arxiv.org/html/2603.07685#S4.SS3.SSS7)

> EP ranks hosting hot experts become compute bottlenecks, causing other ranks to wait at synchronization points

<a id="note-dsv3-dualpipe"></a> **209** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.2.1 DualPipe and Computation-Communication Overlap](https://arxiv.org/html/2412.19437#S3.SS2.SSS1)

> The key idea of DualPipe is to overlap the computation and communication within a pair of individual forward and backward chunks

> …both all-to-all and PP communication can be fully hidden

<a id="note-mcore-fgo-doc"></a> **210** · [参考文献](#ref-doc-6)

[Megatron-LM PR #1913, feat(moe): Fine-grained activation offloading](https://github.com/NVIDIA/Megatron-LM/pull/1913)

NVIDIA · GitHub

Megatron-LM `docs/user-guide/features/fine_grained_activation_offloading.md` at d6316eb45 (added in PR #1913, b97184db5; later commits add CUDA graph capture #3697, the fused grouped MLP module…

> Contributed in collaboration with RedNote

> Combining with Fine-Grained Recomputation

<a id="note-mcore-fgo-pr1913"></a> **211** · [参考文献](#ref-doc-6)

[Megatron-LM PR #1913, feat(moe): Fine-grained activation offloading](https://github.com/NVIDIA/Megatron-LM/pull/1913)

NVIDIA · GitHub

NVIDIA/Megatron-LM PR #1913, "feat(moe): Fine-grained activation offloading", Benchmark section

> …feat(moe): Fine-grained activation offloading

<a id="note-mcore-paged-stash"></a> **212** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§4.3.7 Full CUDA Graphs Coverage for Dropless MoE via Sync-Free Kernels, ECHO, and Paged Stashing](https://arxiv.org/html/2603.07685#S4.F28)

Figure 28: Memory layout comparison across three execution modes.

> …and Figure 28: CUDA graph buffers

> …buffers in all layers are allocated according to the worst-case size

<a id="note-dsv3-s212"></a> **42** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing](https://arxiv.org/html/2412.19437#S2.SS1.SSS2)

> …each token will be sent to at most M nodes, which are selected according to the sum of the highest K_r/M affinity scores

> …at most 4 nodes

<a id="note-pangu-pro-moge"></a> **213** · [参考文献](#ref-2505.21411)

[Pangu Pro MoE: Mixture of Grouped Experts for Efficient Sparsity](https://arxiv.org/abs/2505.21411)

Yehui Tang, Xiaosong Li, Fangcheng Liu et al. · 2025 · arXiv:2505.21411

[§1 Introduction](https://arxiv.org/html/2505.21411#S1)

> …we divide the experts into equal groups and then choose experts from each of the groups. Each group has an identical number of activated experts

> …the experts are assigned to the devices according to the group ID

<a id="note-interns1pro-s21"></a> **214** · [参考文献](#ref-src-interns1pro-s21)

Intern-S1-Pro, 2026, <em>Intern-S1-Pro: Scientific Multimodal Foundation Model at Trillion Scale</em>, arXiv:2603.25040, §2.1 Group Routing

"Combined with the configuration of the Intern s1-pro 1T model ($k=8$) and the EP8 training strategy, we can divide all experts into 8 groups and select the Top-1 expert within each group"; Hub `internlm/Intern-S1-Pro` config.json `router_n_groups 8`, `num_experts 512`, `num_experts_per_tok 8`, `modeling_interns1_pro.py` L367-L380 (top `top_k // router_n_groups` per group).

<a id="note-dsv3-s322"></a> **215** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.2.2 Efficient Implementation of Cross-Node All-to-All Communication](https://arxiv.org/html/2412.19437#S3.SS2.SSS2)

> …will first be transmitted via IB to the GPUs with the same in-node index on its target nodes

> …forwarded via NVLink to specific GPUs that host their target experts

<a id="note-deepep-readme"></a> **216**

DeepSeek-AI, DeepEP README at tag v1.2.1

"To align with the group-limited gating algorithm proposed in the DeepSeek-V3 paper, DeepEP offers a set of kernels optimized for asymmetric-domain bandwidth forwarding, such as forwarding data from NVLink domain to RDMA domain."

<a id="note-terrace-t8"></a> **217** · [参考文献](#ref-2608.27874)

[TerraceMoE: A Cost Model for Hierarchical MoE All-to-All Communication](https://arxiv.org/abs/2608.27874)

Weicheng Xue, Bingqiang Wang, Li Yuan et al. · 2026 · arXiv:2608.27874

[Table 8](https://arxiv.org/html/2608.27874#S7.T8)

Quality cost of the routing constraints at the 20k-step readpoint.

<a id="note-pangu-s32"></a> **218** · [参考文献](#ref-2505.04519)

[Pangu Ultra MoE: How to Train Your Big MoE on Ascend NPUs](https://arxiv.org/abs/2505.04519)

Yehui Tang, Yichun Yin, Yaoyuan Wang et al. · 2025 · arXiv:2505.04519

[§3.2 Drop-and-Pad vs Dropless](https://arxiv.org/html/2505.04519#S3.F6)

Figure 6: Training loss curves for the 20B MoE models trained with drop-and-pad and dropless methods.

> …is effective in improving training speed by bounding the peak computational load on individual experts

> …the dropless method consistently exhibits lower loss

<a id="note-stmoe-cf-mem"></a> **219** · [参考文献](#ref-2202.08906)

[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)

Barret Zoph, Irwan Bello, Sameer Kumar et al. · 2022 · arXiv:2202.08906

[§5.2 Choosing the Capacity Factor and Routing Algorithm](https://arxiv.org/html/2202.08906#S5.SS2)

> Increasing the capacity factor linearly increases the einsums costs, memory for activations, all2all communication costs

<a id="note-vavre-t2"></a> **220** · [参考文献](#ref-2412.09952)

[Llama 3 Meets MoE: Efficient Upcycling](https://arxiv.org/abs/2412.09952)

Aditya Vavre, Ethan He, Dennis Liu et al. · 2024 · arXiv:2412.09952

[§3.2 Training Framework](https://arxiv.org/html/2412.09952#S3.T2)

Table 2: Training performance for different configurations.

> …capacity factor 1 has better MFU than dropless training, since they can prevent the load imbalance issue and have less memory footprint to enable smaller model parallelism

<a id="note-ultraep-f11"></a> **221** · [参考文献](#ref-src-ultraep-f11)

Wei et al., 2026, <em>UltraEP</em>, arXiv:2606.04101, §8.2 and Fig. 11 (training, resumed at global batch 3,500 for 20 more)

average per-rank max/mean imbalance "averaged across all layers and batches" (§8.1) for Megatron-LM against UltraEP, 2.23 against 1.02 on GLM4.5-106B-A12B, 2.86 against 1.03 on Qwen3-235B-A22B, 1.30 against 1.01 on DeepSeek-V3-671B-A37B; UltraEP "rebalances every microbatch and layer" (abstract). The abstract's 1.30 to 4.01 also counts serving prefill.

<a id="note-mcore-echo"></a> **222** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§4.3.7 Full CUDA Graphs Coverage for Dropless MoE via Sync-Free Kernels, ECHO, and Paged Stashing](https://arxiv.org/html/2603.07685#S4.SS3.SSS7)

> …much more expensive than for inference: each cloned expert requires weight communication during forward and gradient reduction during backward

> …with minimal cloning overhead

<a id="note-dsv3-redundant"></a> **223** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.4.1 Prefilling](https://arxiv.org/html/2412.19437#S3.SS4.SSS1)

> …based on statistics collected during the online deployment and are adjusted periodically (e.g., every 10 minutes)

<a id="note-megablocks-f2"></a> **224** · [参考文献](#ref-2211.15841)

[MegaBlocks: Efficient Sparse Training with Mixture-of-Experts](https://arxiv.org/abs/2211.15841)

Trevor Gale, Deepak Narayanan, Cliff Young et al. · 2022 · arXiv:2211.15841

[§2.1 Routing](https://arxiv.org/html/2211.15841#S2.F2)

Figure 2: MoEs Trained on The Pile with Different Capacity Factors.

> …the loss reached by the MoE models decreases significantly as expert capacity is increased

<a id="note-vavre-t4"></a> **225** · [参考文献](#ref-2412.09952)

[Llama 3 Meets MoE: Efficient Upcycling](https://arxiv.org/abs/2412.09952)

Aditya Vavre, Ethan He, Dennis Liu et al. · 2024 · arXiv:2412.09952

[§5.1 Choice of Capacity Factor](https://arxiv.org/html/2412.09952#S5.T4)

Table 4: Model Flops Utilization (MFU) and MMLU accuracy of Llama 3-8B base model continued training (CT) vs upcycled Llama 3-8B E8T2 model with different capacity factors (CF).

> …a lack of regularization that is introduced implicitly by the CF

<a id="note-mobilemoe-sft"></a> **226** · [参考文献](#ref-2605.27358)

[MobileMoE: Scaling On-Device Mixture of Experts](https://arxiv.org/abs/2605.27358)

Yanbei Chen, Hanxian Huang, Ernie Chang et al. · 2026 · arXiv:2605.27358

[§3.4 Scaling MobileMoE with Full Training Recipe](https://arxiv.org/html/2605.27358#S3.SS4)

> …would discard tokens from structured instruction-response pairs, distorting the learning signal and degrading SFT quality

<a id="note-stmoe-t8"></a> **227** · [参考文献](#ref-2202.08906)

[ST-MoE: Designing Stable and Transferable Sparse Expert Models](https://arxiv.org/abs/2202.08906)

Barret Zoph, Irwan Bello, Sameer Kumar et al. · 2022 · arXiv:2202.08906

[Table 8](https://arxiv.org/html/2202.08906#S5.T8)

Comparing capacity factors (CF) and routing algorithms.

<a id="note-dsv2-s224"></a> **228** · [参考文献](#ref-2405.04434)

[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2405.04434

[§2.2.4 Token-Dropping Strategy](https://arxiv.org/html/2405.04434#S2.SS2.SSS4)

> …tokens belonging to approximately 10% of the training sequences will never be dropped. In this way, we can flexibly decide whether to drop tokens during inference according to the efficiency requirements, and always ensure consistency between training and inference.

<a id="note-mcore-fp8-why"></a> **229** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§4.3.5 Reduced-Precision Training: Low-Precision Acceleration](https://arxiv.org/html/2603.07685#S4.SS3.SSS5)

> …often memory-bandwidth bound

> …by reducing data movement and using faster FP8/FP4 Tensor Core operations on Hopper and Blackwell GPUs

<a id="note-mcore-fp8-e2e"></a> **229** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§4.3.5 Reduced-Precision Training: Low-Precision Acceleration](https://arxiv.org/html/2603.07685#S4.SS3.SSS5)

> FP8 training achieves approximately 10% to 25% end-to-end performance improvement for large-scale MoE training on different hardware platforms

<a id="note-dsv3-fp8"></a> **230** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.3.1 Mixed Precision Framework](https://arxiv.org/html/2412.19437#S3.SS3.SSS1)

> …are executed in FP8

> …the embedding module, the output head, MoE gating modules, normalization operators, and attention operators

<a id="note-mcore-fp8-mem"></a> **231** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§5.2.1 Breaking the Memory Wall with Reduced-Precision Training](https://arxiv.org/html/2603.07685#S5.SS2.SSS1)

> FP8 saves approximately 16 GB of activation memory per GPU for DeepSeek-V3

<a id="note-mcore-s51"></a> **232** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§5.1 Why Reduced-Precision Training Matters for MoE](https://arxiv.org/html/2603.07685#S5.SS1)

> Router decisions depend on precise scores

> …could destabilize expert selection

<a id="note-dsv3-fp8-tiles"></a> **233** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.3.2 Improved Precision from Quantization and Multiplication](https://arxiv.org/html/2412.19437#S3.SS3.SSS2)

> …makes low-precision training highly sensitive to activation outliers

<a id="note-ling-fp8"></a> **234** · [参考文献](#ref-2510.22115)

[Every Activation Boosted: Scaling General Reasoner to 1 Trillion Open Language Foundation](https://arxiv.org/abs/2510.22115)

Ling Team, Ang Li, Ben Liu et al. · 2025 · arXiv:2510.22115

[§5.1 FP8 Training](https://arxiv.org/html/2510.22115#S5.SS1)

> …with a relative loss difference within 0.25% (averaging around 0.1%) compared to the BF16 baseline

> +15% MFU improvement over BF16 training

<a id="note-mcore-fp8-recipes"></a> **235** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§5.3.2 Blockwise FP8 on Hopper](https://arxiv.org/html/2603.07685#S5.SS3.SSS2)

> …the recommended FP8 recipe on the Hopper platform

<a id="note-dsv3-fp8-comm"></a> **236** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[§3.3.3 Low-Precision Storage and Communication](https://arxiv.org/html/2412.19437#S3.SS3.SSS3)

> …compatible with FP8 Fprop in MoE up-projections

> A similar strategy is applied to the activation gradient before MoE down-projections. For both the forward and backward combine components, we retain them in BF16 to preserve training precision in critical parts of the training pipeline.

<a id="note-dsv3-fp8-val"></a> **237** · [参考文献](#ref-2412.19437)

[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)

DeepSeek-AI, Aixin Liu, Bei Feng et al. · 2024 · arXiv:2412.19437

[Appendix B Ablation Studies for Low-Precision Training](https://arxiv.org/html/2412.19437#A2)

<a id="note-nemotron3s-nvfp4"></a> **238** · [参考文献](#ref-2604.12374)

[Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2604.12374)

NVIDIA, Aakshita Chandiramani, Aaron Blakeman et al. · 2026 · arXiv:2604.12374

[§2 Pretraining](https://arxiv.org/html/2604.12374#S2.T3)

Table 3: Precision by Layer Type

<a id="note-nemotron3u-nvfp4"></a> **239** · [参考文献](#ref-2606.15007)

[Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2606.15007)

NVIDIA, Aaron Blakeman, Aaron Thomas et al. · 2026 · arXiv:2606.15007

[§2.2 NVFP4 Pretraining](https://arxiv.org/html/2606.15007#S2.SS2)

> …below 0.4% on average

<a id="note-mcore-fp4-mem"></a> **231** · [参考文献](#ref-2603.07685)

[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)

Zijie Yan, Hongxiao Bai, Xin Yao et al. · 2026 · arXiv:2603.07685

[§5.2.1 Breaking the Memory Wall with Reduced-Precision Training](https://arxiv.org/html/2603.07685#S5.SS2.SSS1)

> …in FP8/FP4 instead of BF16, the memory footprint is reduced by 50%/75%

<a id="note-nvfp4-hw"></a> **240** · [参考文献](#ref-2509.25149)

[Pretraining Large Language Models with NVFP4](https://arxiv.org/abs/2509.25149)

NVIDIA, Felix Abecassis, Anjulie Agrusa et al. · 2025 · arXiv:2509.25149

<a id="note-fp4-hopper"></a> **241** · [参考文献](#ref-2603.02731)

[Practical FP4 Training for Large-Scale MoE Models on Hopper GPUs](https://arxiv.org/abs/2603.02731)

Wuyue Zhang, Chongdong Huang, Chunbo You et al. · 2026 · arXiv:2603.02731

[§1 Introduction](https://arxiv.org/html/2603.02731#S1)

> …software-emulated MXFP4 for MoE training on Hopper GPUs. At the 671B parameter scale, our method reduces peak activation memory by 14.8% (11.8 GB), improves throughput by 12.5% (from 1157 to 1302 tokens/GPU/s), and matches the convergence of strong FP8 baselines

<a id="note-nemotron3s-zeros"></a> **242** · [参考文献](#ref-2604.12374)

[Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2604.12374)

NVIDIA, Aakshita Chandiramani, Aaron Blakeman et al. · 2026 · arXiv:2604.12374

[Figure 6](https://arxiv.org/html/2604.12374#S2.F6)

Channel Magnitude Patterns in Weights of Expert Layers in Nemotron 3 Super.

<a id="note-kcut-cost"></a> **243** · [参考文献](#ref-2609.04575)

[Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575)

Xing Chen, Hengshuai Yao · 2026 · arXiv:2609.04575

[Cost accounting.](https://arxiv.org/html/2609.04575#Sx7.SS0.SSS0.Px7)

> …a 17% end-to-end reduction against the ~3.0B parameters per token

> Memory is unchanged (all E experts stay resident)

<a id="note-lexi-gate"></a> **244** · [参考文献](#ref-src-lexi-gate)

Chitty-Venkata, Madireddy, Emani and Vishwanath, 2025, <em>LExI: Layer-Adaptive Active Experts for Efficient MoE Model Inference</em>, arXiv:2509.02753

the gate is a softmax over the top-k logits, TopK selecting the experts and "Softmax normalizes their scores into a probability distribution", so the weights are renormalized over whatever k a layer is given.

<a id="note-kcut-t3"></a> **245** · [参考文献](#ref-2609.04575)

[Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575)

Xing Chen, Hengshuai Yao · 2026 · arXiv:2609.04575

Table 3

Cumulative router softmax mass by rank on Qwen3.6-35B-A3B, averaged over tokens and layers.

<a id="note-kcut-t5"></a> **246** · [参考文献](#ref-2609.04575)

[Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575)

Xing Chen, Hengshuai Yao · 2026 · arXiv:2609.04575

Table 5

MMLU, 5-shot, greedy, paired McNemar test against each model’s native baseline.

<a id="note-kcut-appa"></a> **247** · [参考文献](#ref-2609.04575)

[Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575)

Xing Chen, Hengshuai Yao · 2026 · arXiv:2609.04575

[Appendix A Appendix A: A Third Architecture](https://arxiv.org/html/2609.04575#A1)

> …whereas the identical intervention costs +356% on Qwen

> A matched k1/k2 replication on this architecture remains future work

<a id="note-emoe-s32"></a> **248** · [参考文献](#ref-2509.21892)

[Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts](https://arxiv.org/abs/2509.21892)

Naibin Gu, Zhenyu Zhang, Yuchen Feng et al. · 2025 · arXiv:2509.21892

[§3.2 Findings and Analysis](https://arxiv.org/html/2509.21892#S3.SS2)

> …causes performance to degrade rapidly

> …stems from insufficient learning of diverse expert combinations during training

<a id="note-kcut-ppl"></a> **249** · [参考文献](#ref-2609.04575)

[Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models](https://arxiv.org/abs/2609.04575)

Xing Chen, Hengshuai Yao · 2026 · arXiv:2609.04575

Table 4

Perplexity relative to the native baseline (absolute PPL in the native rows).

> Perplexity is minimized at k2 equal to the trained k on both models and all three corpora

<a id="note-gptoss-mxfp4"></a> **250** · [参考文献](#ref-2508.10925)

[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)

OpenAI, Sandhini Agarwal, Lama Ahmad et al. · 2025 · arXiv:2508.10925

[§2.1 Quantization](https://arxiv.org/html/2508.10925#S2.SS1)

> We post-trained the models with quantization of the MoE weights to MXFP4 format, where weights are quantized to 4.25 bits per parameter. The MoE weights are responsible for 90+% of the total parameter count

> …on a single 80GB GPU

<a id="note-dsv4-fp4qat"></a> **251** · [参考文献](#ref-2606.19348)

[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)

DeepSeek-AI, Anyi Xu, Bangcai Lin et al. · 2026 · arXiv:2606.19348

[§5.2.1 FP4 Quantization-Aware Training](https://arxiv.org/html/2606.19348#S5.SS2.SSS1)

<a id="note-glm5-int4"></a> **252** · [参考文献](#ref-2602.15763)

[GLM-5: from Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)

GLM-5-Team, Aohan Zeng, Xin Lv et al. · 2026 · arXiv:2602.15763

[§2.4.3 INT4 Quantization-aware training](https://arxiv.org/html/2602.15763#S2.SS4.SSS3)

> …we apply INT4 QAT in the SFT stage

> …standard Attention and MLP blocks use W8A8 (INT8), while the MoE experts are compressed to W4A8 (INT4)

<a id="note-lowbit-experts-cfg"></a> **253** · [参考文献](#ref-src-lowbit-experts-cfg)

Hub config.json `quantization_config`, [`Zyphra/ZAYA1-8B-MXFP4-Experts`](https://huggingface.co/Zyphra/ZAYA1-8B-MXFP4-Experts/blob/d8602cda89e0f5f8ff268593778f4f27c8cbfe65/config.json)

(`mxfp4-pack-quantized`, group 32, `ignore: ["re:^(?!.*experts).*$"]`); [`moonshotai/Kimi-K2-Thinking`](https://huggingface.co/moonshotai/Kimi-K2-Thinking/blob/a51ccc050d73dab088bf7b0e2dd9b30ae85a4e55/config.json) (int, 4 bits, group 32; `ignore`: `lm_head`, `self_attn`, `shared_experts`, dense `mlp` projections); [`Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-GPTQ-Int4/blob/3af5ca2972faf6de1fd6f4efc4d8d319ca751e8b/config.json) (gptq, 4 bits, group 128; `dynamic` excludes `lm_head`, `embed_tokens`, `.*attn.*`, `.*shared_expert.*`, `.*mtp.*`), the same in `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4`.

<a id="note-lowbit-all-cfg"></a> **254** · [参考文献](#ref-src-lowbit-all-cfg)

Hub config.json `quantization_config`, [`Qwen/Qwen3-30B-A3B-GPTQ-Int4`](https://huggingface.co/Qwen/Qwen3-30B-A3B-GPTQ-Int4/blob/9b534e4318b7ebc3c961a839f13eb18b1833f441/config.json)

and [`tencent/Hunyuan-A13B-Instruct-GPTQ-Int4`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct-GPTQ-Int4/blob/835e6eb3eafc5bc9b00865592fd49cce5d0adce4/config.json): gptq, 4 bits, group 128, no `dynamic`, `modules_to_not_convert` or ignore list. Their safetensors headers hold `qweight` for attention and expert projections (Hunyuan also its shared MLP), while the router (`mlp.gate`, F16 in Qwen; `mlp.gate.wg`, F32 in Hunyuan), the embeddings and Qwen's `lm_head` stay unquantized.

<a id="note-deepinfer-qa-chunk"></a> **255** · [参考文献](#ref-doc-2)

[DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)

DeepSeek-AI · GitHub, deepseek-ai/DeepInfer

[DeepSeek-AI, <em>DeepSeek V4.1 Flash Inference Deployment Q&A</em>, github.com/deepseek-ai/DeepInfer `doc/inference_deployment_qa.md` (commit 774ce244; Chinese PDF in 8b161497), "Prefill Load Balancer"](https://github.com/deepseek-ai/DeepInfer)

> Prefill Load Balancer

> …the largest that stays within the 32,768-token budget

<a id="note-deepinfer-qa-par"></a> **256** · [参考文献](#ref-doc-2)

[DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)

DeepSeek-AI · GitHub, deepseek-ai/DeepInfer

[DeepSeek-AI, <em>DeepSeek V4.1 Flash Inference Deployment Q&A</em>, github.com/deepseek-ai/DeepInfer `doc/inference_deployment_qa.md` (commit 774ce244; Chinese PDF in 8b161497), "Inference system overview"](https://github.com/deepseek-ai/DeepInfer)

> Inference system overview

> Expert parallelism (EP) for the MoE part within a (super)node: increases batch size and GPU matrix-multiplication efficiency, and therefore throughput

<a id="note-deepinfer-qa-wideep"></a> **257** · [参考文献](#ref-doc-2)

[DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)

DeepSeek-AI · GitHub, deepseek-ai/DeepInfer

[DeepSeek-AI, <em>DeepSeek V4.1 Flash Inference Deployment Q&A</em>, github.com/deepseek-ai/DeepInfer `doc/inference_deployment_qa.md` (commit 774ce244; Chinese PDF in 8b161497), chart `doc/images/wide_ep_decode_pareto.png`, "EP8 vs. EP64 benchmark data"](https://github.com/deepseek-ai/DeepInfer)

> EP8 vs. EP64 benchmark data

<a id="note-deepinfer-qa-unit"></a> **258** · [参考文献](#ref-doc-2)

[DeepSeek V4.1 Flash Inference Deployment Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)

DeepSeek-AI · GitHub, deepseek-ai/DeepInfer

[DeepSeek-AI, <em>DeepSeek V4.1 Flash Inference Deployment Q&A</em>, github.com/deepseek-ai/DeepInfer `doc/inference_deployment_qa.md` (commit 774ce244; Chinese PDF in 8b161497), "How large does the smallest deployment unit have to be?"](https://github.com/deepseek-ai/DeepInfer)

> How large does the smallest deployment unit have to be?

> …the GPU ratio between P and D is roughly 1:1. Since the recommended decode configuration is EP64 or above, the smallest efficient deployment unit is 64 GPUs of prefill plus 64 GPUs of decode.

<a id="note-deepinfer-ft"></a> **259** · [参考文献](#ref-doc-1)

[DeepSeek V4.1 Flash 大规模推理部署实践 (the DeepInfer release post)](https://zhuanlan.zhihu.com/p/2095560295930508953)

DeepSeek-AI · Zhihu

DeepSeek-AI, <em>DeepSeek V4.1 Flash 大规模推理部署实践</em>, [Zhihu](https://zhuanlan.zhihu.com/p/2095560295930508953), fault tolerance

> 大 EP 部署下，一个实例的全部卡构成单一通信域，任意一张卡故障即导致整个实例不可用

<a id="note-step3-s3"></a> **260** · [参考文献](#ref-2507.19427)

[Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427)

StepFun, Bin Wang, Bojun Wang et al. · 2025 · arXiv:2507.19427

[§3 Attention-FFN Disaggregation](https://arxiv.org/html/2507.19427#S3)

> …one of the first production quality serving systems that leverages the Attention-FFN Disaggregation (AFD) idea

> …have a smaller number of parameters, but require storing the key-value cache

<a id="note-msi-abs"></a> **261** · [参考文献](#ref-2504.02263)

[MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism](https://arxiv.org/abs/2504.02263)

Ruidong Zhu, Ziheng Jiang, Chao Jin et al. · 2025 · arXiv:2504.02263

> …attention and FFN modules within each model layer

> …up to 1.90× higher per-GPU throughput than state-of-the-art solutions

<a id="note-afd-ledger"></a> **262** · [参考文献](#ref-2608.04502)

[AFD-Ledger: Deployment Provisioning for Attention--FFN Disaggregation](https://arxiv.org/abs/2608.04502)

Chengyu Qiu, Xiao Fu, Fengcun Li et al. · 2026 · arXiv:2608.04502

> …homogeneous AFD improves fixed-budget throughput in only a minority of the studied settings

> …an offline analytical provisioning system

<a id="note-vllm-dbo"></a> **263** · [参考文献](#ref-src-vllm-dbo)

vLLM at 790be385, [`vllm/config/parallel.py#L275-L276`](https://github.com/vllm-project/vllm/blob/790be385c8a69f45ec9a7a85ef00836d1684060f/vllm/config/parallel.py#L275-L276)

> Enable dual batch overlap for the model executor

<a id="note-step3-t8"></a> **264** · [参考文献](#ref-2507.19427)

[Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427)

StepFun, Bin Wang, Bojun Wang et al. · 2025 · arXiv:2507.19427

[Table 8](https://arxiv.org/html/2507.19427#S7.T8)

Performance comparison with reported number of DSv3 under 20 tokens/s decoding SLA.

> …under 20 tokens/s decoding SLA

<a id="note-step3-s54"></a> **265** · [参考文献](#ref-2507.19427)

[Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427)

StepFun, Bin Wang, Bojun Wang et al. · 2025 · arXiv:2507.19427

[§5.3 FFN’s Batch Requirement for High MFU](https://arxiv.org/html/2507.19427#S5.SS3)

> 8 experts are chosen from 256 plus one shared expert, then S = 9/256

> Step-3 chooses a sparsity of around 0.08 (including shared expert)

<a id="note-step3-s55"></a> **266** · [参考文献](#ref-2507.19427)

[Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding](https://arxiv.org/abs/2507.19427)

StepFun, Bin Wang, Bojun Wang et al. · 2025 · arXiv:2507.19427

[§5.5 Discussion: Workaround for Over-sparsity](https://arxiv.org/html/2507.19427#S5.SS5)

> MoE Routing Restrictions

> Step-3's design avoids this sparsity issue ... and eliminates the need for any routing restrictions

<a id="note-r3-engines"></a> **267** · [参考文献](#ref-2510.11370)

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

[§1 Introduction](https://arxiv.org/html/2510.11370#S1)

> SGLang ... for rollout and Megatron ... for training

> …can lead to divergent token probabilities

<a id="note-gspo-drift"></a> **268** · [参考文献](#ref-2507.18071)

[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)

Chujie Zheng, Shixuan Liu, Mingze Li et al. · 2025 · arXiv:2507.18071

[§5.3 Benefit of GSPO for MoE Training, Background](https://arxiv.org/html/2507.18071#S5.SS3.SSS0.Px1)

> …with the 48-layer Qwen3-30B-A3B-Base model, after each RL gradient update and for the same rollout sample, there are roughly 10% of the experts activated under the new policy πθ that are different from those under the old policy πθold

<a id="note-r3-mismatch"></a> **269**

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

[§3.2 Routing Discrepancies between Training and Inference in MoE Models](https://arxiv.org/html/2510.11370#S3.SS2)

> …approximately 10% of the routers select different experts during training compared to inference

<a id="note-r3-kl"></a> **270** · [参考文献](#ref-2510.11370)

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

> …decrease from 1.5e-3 to 7.5e-4, which is near the 6.4e-4 observed for the dense model

<a id="note-v32-keep-routing"></a> **271** · [参考文献](#ref-src-v32-keep-routing)

DeepSeek-AI, 2025, <em>DeepSeek-V3.2</em>, arXiv:2512.02556

"we preserve the expert routing paths used during sampling in the inference framework and enforce the same routing paths during training".

<a id="note-mimo-r3"></a> **272**

Xiaomi, 2026, <em>MiMo-V2-Flash Technical Report</em>, arXiv:2601.02780

SGLang rollouts and a Megatron trainer, "Rollout Routing Replay (R3) ... to train RL using the same routed experts from rollout".

<a id="note-instella-r3"></a> **273**

[Instella-MoE Technical Report](https://arxiv.org/abs/2609.00791)

Jiang Liu, Sudhanshu Ranjan, Prakamya Mishra et al. · 2026 · arXiv:2609.00791

> MoE-aware train/inference consistency

> …we enable Rollout Routing Replay (R3) ..., which fixes the expert-assignment decisions made during sampling by recording and replaying them inside the training forward pass

<a id="note-k25-mask"></a> **274** · [参考文献](#ref-src-k25-mask)

Kimi Team, 2026, <em>Kimi K2.5: Visual Agentic Intelligence</em>, arXiv:2602.02276

a token-level clip "to mitigate the off-policy divergence amplified by discrepancies between training and inference frameworks", "gradients for tokens falling outside this range are zeroed out"; no routing replay in the full text (grep).

<a id="note-mellum2-icepop"></a> **275**

[Mellum2 Technical Report](https://arxiv.org/abs/2605.31268)

Marko Kojic, Ivan Bondyrev, Aral de Moor et al. · 2026 · arXiv:2605.31268

> Train versus inference importance sampling

> …may dispatch a token to a different expert than the trainer-side router

<a id="note-r3-t1"></a> **276** · [参考文献](#ref-2510.11370)

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

[Table 1](https://arxiv.org/html/2510.11370#S5.T1)

Main evaluation results.

<a id="note-r3-gains"></a> **267** · [参考文献](#ref-2510.11370)

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

[§1 Introduction](https://arxiv.org/html/2510.11370#S1)

> …significant improvements in training stability and performance

<a id="note-qwen-rl-r3"></a> **277** · [参考文献](#ref-2512.01374)

[Stabilizing Reinforcement Learning with LLMs: Formulation and Practices](https://arxiv.org/abs/2512.01374)

Chujie Zheng, Kai Dang, Bowen Yu et al. · 2025 · arXiv:2512.01374

[§4.3 Results of On-policy Training](https://arxiv.org/html/2512.01374#S4.SS3)

> Applying R3 in on-policy training does not yield performance gains

<a id="note-esrl-t1"></a> **278** · [参考文献](#ref-2609.13058)

[Expert-Space Exploration in MoE Reinforcement Learning](https://arxiv.org/abs/2609.13058)

Hongyi He, Zhenghao Lin, Xiao Liu et al. · 2026 · arXiv:2609.13058

[Table 1](https://arxiv.org/html/2609.13058#S4.T1)

Evaluation results on mathematical reasoning benchmarks.

<a id="note-r3-overhead"></a> **279** · [参考文献](#ref-2510.11370)

[Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370)

Wenhan Ma, Hailin Zhang, Liang Zhao et al. · 2025 · arXiv:2510.11370

[§4.1 Implementation](https://arxiv.org/html/2510.11370#S4.SS1)

> …an overall latency overhead below 3% during the rollout phase

<a id="note-gspo-replay"></a> **268** · [参考文献](#ref-2507.18071)

[Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)

Chujie Zheng, Shixuan Liu, Mingze Li et al. · 2025 · arXiv:2507.18071

[§5.3 Benefit of GSPO for MoE Training, Benefit of GSPO](https://arxiv.org/html/2507.18071#S5.SS3.SSS0.Px3)

> …incurs additional memory and communication overhead and can also limit the actual capacity of the MoE model

> …eliminates the dependency on Routing Replay

<a id="note-trl-is"></a> **280** · [参考文献](#ref-src-trl-is)

TRL, `trl/trainer/grpo_config.py` at 3749f2a, [`importance_sampling_level`](https://github.com/huggingface/trl/blob/3749f2a59fdcd3b6435243faa44eedf2903bc30e/trl/trainer/grpo_config.py#L208-L213)

"`\"sequence\"` averages the log-probability ratios across valid tokens to produce a single ratio per sequence", citing GSPO; default `"token"`; [`vllm_importance_sampling_correction`](https://github.com/huggingface/trl/blob/3749f2a59fdcd3b6435243faa44eedf2903bc30e/trl/trainer/grpo_config.py#L322-L341) (default `True`: "apply Importance Sampling (IS) to correct for the mismatch between vLLM completion logprobs and recomputed training logprobs"; default mode `"sequence_mask"`: "Sequences with ratios outside \[C_min, C_max\] are masked out"; C_max default 3.0).

<a id="note-deepinfer-bi"></a> **281** · [参考文献](#ref-doc-3)

[DeepInfer](https://github.com/deepseek-ai/DeepInfer)

DeepSeek-AI · GitHub

[DeepSeek-AI, DeepInfer README, github.com/deepseek-ai/DeepInfer (commit 9bd9cf24), "Feature details and configuration"](https://github.com/deepseek-ai/DeepInfer)

> Feature details and configuration

> Batch-invariant inference: keep model results identical across different batch compositions. Enable with (NVIDIA only)

<a id="note-step5-rl"></a> **282** · [参考文献](#ref-doc-8)

[Inside Step 5 Preview](https://platform.stepfun.ai/blog/inside-step-5-preview)

StepFun · blog

StepFun, <em>Inside Step 5 Preview</em> (technical blog, [platform.stepfun.ai/blog/inside-step-5-preview](https://platform.stepfun.ai/blog/inside-step-5-preview)), "Zero Training-Inference Mismatch"

> Zero Training-Inference Mismatch

> At we fully aligned the operators between training and inference: the difference is exactly zero

<a id="note-nemorl-freeze"></a> **283** · [参考文献](#ref-src-nemorl-freeze)

NVIDIA NeMo-RL at fb121a00, [`examples/nemo_gym/nemotron-3-super/stage1_rlvr.yaml#L59-L61`](https://github.com/NVIDIA-NeMo/RL/blob/fb121a00d6b49cffd59e9e13e6c92215008b948e/examples/nemo_gym/nemotron-3-super/stage1_rlvr.yaml#L59-L61) (`async_grpo: enabled: true`, `max_trajectory_age_steps: 1`)

Megatron at d6316eb45: [`moe_utils.py#L936-L939`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L936-L939) adds `expert_bias` to the scores for top-k selection only and gathers the weights from the unbiased scores; [`#L1258-L1262`](https://github.com/NVIDIA/Megatron-LM/blob/d6316eb45bf1bfbb6f1f848c0b56e55166564d80/megatron/core/transformer/moe/moe_utils.py#L1260-L1263) moves it each update by the sign of the load error times the rate.

<a id="note-quads"></a> **284** · [参考文献](#ref-2607.15810)

[QUADS: Stabilizing NVFP4 Reinforcement Learning for MoE via QUantization-error Alignment across Dual Sides](https://arxiv.org/abs/2607.15810)

Zhengyang Zhuge, Hao Yu, Xin Wang et al. · 2026 · arXiv:2607.15810

> NVFP4 rollout with BF16 training collapses after roughly 150 steps

> …activation quantization, not weight quantization, is the dominant driver of log-probability divergence and reward collapse

用 ❤️ 和 [research article 模板](https://huggingface.co/spaces/tfrere/research-article-template) 构建

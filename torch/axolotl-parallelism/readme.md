# Axolotl 的多维并行：从 ParallelismConfig 的 DeviceMesh 到 FSDP2、TP 与 CP 的组合

以 Axolotl 的 [`examples/distributed-parallel/qwen3-8b-fsdp-tp-cp.yaml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/examples/distributed-parallel/qwen3-8b-fsdp-tp-cp.yaml#L1-L19) 为起点：8 张卡、`dp_shard_size: 2`、`context_parallel_size: 2`、`tensor_parallel_size: 2`，到底哪些 rank 组成 TP 组、哪些 rank 组成 CP ring、FSDP2 又沿哪一组 rank 分片？在 Axolotl 源码里找不到一个叫作 `parallel` 的中央模块：并行度归一化留在 [`utils/distributed.py`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/distributed.py#L299-L382)，DeviceMesh 由 Accelerate 的 [`ParallelismConfig`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/parallelism_config.py#L211-L272) 构建，层内切分交给 Transformers 的 `tp_plan`，CP 的序列切分写在 Axolotl 的 forward hook 里，ring 通信则在 `ring-flash-attn` 内部。沿这条链路拆开看，"Axolotl 支持 ND Parallelism"的实际含义是：**它自己只拥有配置翻译、补丁和 CP 的输入切分，拓扑与算子边界几乎全部委托给了上游**。

本文把"用户写下的几个整数"到"每个 rank 所在的通信组"再到"一次 forward 中谁切序列、谁切参数、谁做 all-reduce"串成一条可复算的链路。FSDP2 的参数分片与通信原理见 [FSDP2 系统学习教程](../fsdp2/readme.md)；跨框架的并行与显存取舍见 [训练后端横评](../../rlhf/training-backend-landscape/readme.md)；loss 侧在 TP/CP/FSDP2 组合下的记账、优化器与 checkpoint 恢复见另篇 [Axolotl 的 loss、优化器与恢复语义](../axolotl-loss-optimizer/readme.md)，本篇聚焦并行拓扑与 ring attention。sequence packing 的细节由配套的 packing 文章展开，本文只保留它与 `varlen_llama3` 的衔接点。

本文按四步展开：

1. 先把四种并行切法还原成"同一组 rank 的四种分组方式"，看一个 8 卡配置如何分解到 mesh 的三个维度；
2. 沿 `axolotl train` 的生命周期，看 mesh 在模型加载、FSDP2 prepare、DataLoader 与 CP context 中分别被谁消费；
3. 进入一次 forward：TP 怎么切线性层、FSDP2 如何沿 `dp_shard_cp` 分片、CP pre-hook 如何切序列，以及 ring attention 的负载与显存曲线；
4. 回到工程边界：哪些组合会被校验拒绝，哪些是静默失效，`zigzag`/`stripe` 为什么当前尚未开放。

下文关于补丁动机的分析直接依据源码中的注释与控制流。

---

## 一、并行的四种切法：先回答"哪些 rank 应该共享什么"

大模型训练一步里同时存在四类会被显存和通信牵动的对象：**参数、梯度与 optimizer state**，**激活值**，**最后一层的 logits 与 loss 中间量**，以及**每个 rank 各自读到的 batch**。所谓并行维度，本质上是对这几类对象做不同的分组；分组一旦确定，哪些 rank 必须通信、哪些 rank 必须拿到同一份数据也就跟着确定了。

| 并行维度 | 切的是什么 | 同组 rank 的数据关系 | 新增通信 | Axolotl 字段 |
| --- | --- | --- | --- | --- |
| FSDP2 shard | 参数、梯度、optimizer state | 各自拿不同 batch | 参数 all-gather、梯度 reduce-scatter | `dp_shard_size` |
| HSDP replicate | 模型副本（不切参数） | 各自拿不同 batch | 副本间梯度同步 | `dp_replicate_size` |
| TP | 单层线性层权重（列切或行切） | 同一 batch、同一层 | 层内 all-reduce / all-gather | `tensor_parallel_size` |
| CP | 序列维的激活与 attention | 同一 batch、不同 token 片段 | ring attention 的 K/V 交换 | `context_parallel_size` |
| EP（本文只作边界） | MoE 的专家权重 | 各自拿不同 batch | dispatch / combine | `expert_parallel_size` |

这张表里有两个容易被 YAML 掩盖的约束。第一，所有启用的维度相乘必须等于 `WORLD_SIZE`，否则多出来的 rank 无处安放，Axolotl 的 `_get_parallel_config_kwargs()` 会在最后检查 `remaining_world_size`。第二，TP 与 CP 不是数据并行维度：同一 TP 组负责切同一层参数，同一 CP 组负责切同一条序列，因此它们不会增加数据吞吐，只能把"单卡装不下"变成"多卡合作装下"。

用 `qwen3-8b-fsdp-tp-cp.yaml` 的 8 卡配置算一遍：world size 是 8，TP=2、CP=2，剩下的 `8 / 2 / 2 = 2` 被自动归入 `dp_shard`。于是有效数据并行度是 2，不是 8；`cfg.batch_size` 会被乘以 2，而不是乘以 8。它对应的是 [`normalize_config()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/config/__init__.py#L229-L237) 里把 CP/TP 从 world size 扣掉的批大小归一化：

```python
# src/axolotl/utils/config/__init__.py:229-237
if cfg.world_size != 1:
    cfg.device_map = {"": int(os.environ.get("LOCAL_RANK", 0))}
    if cfg.fsdp or cfg.fsdp_config or cfg.ddp:
        effective_world_size = (
            cfg.world_size
            // (cfg.context_parallel_size or 1)
            // (cfg.tensor_parallel_size or 1)
        )
        cfg.batch_size = cfg.batch_size * effective_world_size
```

这段代码的前提是 `cfg.world_size` 已经从 `WORLD_SIZE` 取出、`context_parallel_size` 与 `tensor_parallel_size` 也已在校验阶段补成 1 或真实值。`docs/nd_parallelism.qmd` 将 EP 归为与 FSDP 正交的专家分片维度；Axolotl 的 `prepare_data_loader` 补丁（[`parallelism_config.py:313-365`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/parallelism_config.py#L313-L365)）把 EP 计入数据并行度（`num_processes = fsdp_size * dp_size * ep_size`），而 `normalize_config()` 在计算 `cfg.batch_size` 时仅除以 CP 与 TP，使两处对 EP rank 独立读取不同 batch 的语义保持一致。批大小算错不会让训练立刻报错，但会让学习率调度、梯度累积与日志里的 global batch 全部对不上，是 ND 并行里最隐蔽的语义偏移之一。

到这一步，驱动问题才摆得出来：**一组 rank 同时属于多个通信组（例如 rank 0 可能既是 TP 组 `[0,1]` 的成员，又是 CP 组 `[0,2]` 的成员，还要在 FSDP 组 `[0,2,4,6]` 里分片），Axolotl 靠什么把"几个整数"变成这些分组？** 答案不是手写 `dist.new_group`，而是一张有名字的 `DeviceMesh`。

---

## 二、执行场景：一份 8 卡 YAML 在哪些时刻改变行为

[`examples/distributed-parallel/qwen3-8b-fsdp-tp-cp.yaml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/examples/distributed-parallel/qwen3-8b-fsdp-tp-cp.yaml#L1-L19) 是理解整条链最合适的样本，它把 FSDP2、TP、CP 和 CCE 插件放在同一份配置里。下面只摘出并行相关的字段：

```yaml
# examples/distributed-parallel/qwen3-8b-fsdp-tp-cp.yaml:1-19（节选）
base_model: Qwen/Qwen3-8B
plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin
dp_shard_size: 2
context_parallel_size: 2
tensor_parallel_size: 2
fsdp_version: 2
fsdp_config:
  offload_params: false
  state_dict_type: FULL_STATE_DICT
  auto_wrap_policy: TRANSFORMER_BASED_WRAP
  transformer_layer_cls_to_wrap: Qwen3DecoderLayer
  reshard_after_forward: true
```

这份配置的目标模型 Qwen3-8B 有 `vocab_size=151936`、`hidden_size=4096`、`tie_word_embeddings=false`，后文算 logits 与权重显存时会用到这组数字。插件注册 CCE 是为了让最后一层不物化 logits，它与并行拓扑没有直接关系，但会改变 CP 与 TP 组合下"loss 层还剩多少显存"的账，详见另篇 [loss 与优化器文章](../axolotl-loss-optimizer/readme.md)。

从 `axolotl train` 到第一个 training step，并行相关的状态在若干阶段被写入，下图画出与拓扑、双 `DeviceMesh` 构建和 patch 有关的主链：

<div align="center">
  <img src="./pics/lifecycle-mesh-flow.svg" alt="Axolotl 多维并行生命周期与双 DeviceMesh 构建链路：从配置归一化与环境变量注入，经模型加载侧 DeviceMesh #1 和训练运行侧 DeviceMesh #2，到每个训练步的数据与通信执行" width="100%">
</div>

这里有一条后面会反复回来的分叉：**mesh 其实被构建了两次**。一次在 [`ModelLoader._set_parallel_config()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/model.py#L562-L567) 里，供 TP 加载和后续模型侧逻辑使用；一次在 [`Accelerator.__init__()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/accelerator.py#L453-L475) 里，由 `setup_parallelism_envs()` 写下的环境变量触发，供 DataLoader、FSDP2 和 CP 使用。两者输入同源，但生命周期不同，源码里没有任何断言保证它们逐字段一致。

| 阶段 | 谁在读并行配置 | 产出 | 是否每 step |
| --- | --- | --- | --- |
| 配置归一化 | `validate_config` / `normalize_config` | 校验后的尺寸、`batch_size` | 否，进程启动一次 |
| 环境注入 | `setup_parallelism_envs` | `PARALLELISM_CONFIG_*`、`ACCELERATE_ALLOW_CP_STANDALONE` | 否 |
| 模型加载 | `ModelLoader._set_parallel_config` | `ParallelismConfig` + `DeviceMesh`，用于 `tp_plan` | 否 |
| Accelerator | `Accelerator.__init__` | `state.parallelism_config`、`state.device_mesh` | 否 |
| DataLoader | `prepare_data_loader` | TP/CP rank 共享 batch 的视角 | 构造时一次 |
| FSDP2 prepare | `fsdp2_prepare_model` | `fully_shard` 的 shard mesh | 否 |
| CP context | `SequenceParallelContextManager` | CP group、ring patch、hooks | 构造时一次 |
| 每个 step | DataLoader/hook/ring | 切好的 local chunk、局部 loss | 是 |

---

## 三、Mesh 构建：先扣掉 TP/CP/EP，再让剩余 rank 归 FSDP

配置归一化的入口是 [`build_parallelism_config()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/distributed.py#L299-L317)：它把 `world_size` 与各个 `*_size` 交给 [`_get_parallel_config_kwargs()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/distributed.py#L320-L382)，拿到 kwargs 后构造 Accelerate 的 `ParallelismConfig`，再调用 `build_device_mesh("cuda")`。这里有一次"构造型"的调用，也有一次"读取环境变量型"的调用；模型加载阶段走的是前者。

```python
# src/axolotl/utils/distributed.py:299-317
def build_parallelism_config(cfg):
    pc_kwargs = _get_parallel_config_kwargs(
        get_world_size(),
        cfg.tensor_parallel_size,
        cfg.context_parallel_size,
        cfg.dp_shard_size,
        cfg.dp_replicate_size,
        bool(cfg.fsdp or cfg.fsdp_config),
        getattr(cfg, "expert_parallel_size", None),
    )

    if pc_kwargs:
        parallelism_config = ParallelismConfig(
            **pc_kwargs,
        )
        device_mesh = parallelism_config.build_device_mesh("cuda")

        return parallelism_config, device_mesh
    return None, None
```

真正决定"world size 怎么拆"的是 `_get_parallel_config_kwargs()`。当前基线已经把 `expert_parallel_size` 放进了这个函数：EP 在最前面先被扣掉，注释写得很直白，否则后面的自动填充会把 EP rank 塞进 `dp_replicate_size`。之后才依次处理 TP 与 CP，再把剩余 rank 自动归入 `dp_shard` 或 `dp_replicate`：

```python
# src/axolotl/utils/distributed.py:342-380（节选，EP 处理在 334-340 行）
if tensor_parallel_size and tensor_parallel_size > 1:
    pc_kwargs["tp_size"] = tensor_parallel_size
    remaining_world_size = remaining_world_size // tensor_parallel_size

if context_parallel_size and context_parallel_size > 1:
    pc_kwargs["cp_size"] = context_parallel_size
    remaining_world_size = remaining_world_size // context_parallel_size

if dp_shard_size is None and dp_replicate_size in (None, 1):
    if remaining_world_size > 1:
        pc_kwargs["dp_shard_size"] = remaining_world_size
        remaining_world_size = 1

if dp_replicate_size and dp_replicate_size > 1:
    pc_kwargs["dp_replicate_size"] = dp_replicate_size
    remaining_world_size = remaining_world_size // dp_replicate_size
# ... 显式 dp_shard 的校验、剩余 rank 的补齐，以及最后的兼容性报错
```

这段函数的推导顺序带来几个直接后果。用户省略 `dp_shard_size` 时，剩下没有分配掉的 rank 会被自动当成 FSDP shard 维度，所以"只写了 TP 和 CP"在剩余 rank 大于 1 时仍会自动开启 FSDP 分片。而在剩余 rank 大于 1 且未启用 `fsdp_config` 时，显式设置 `dp_shard_size > 1` 会直接触发 `ValueError`（[`distributed.py:360-364`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/distributed.py#L360-L364)），原因是缺少对应的 FSDP 配置；如果显式设置了 `dp_shard_size` 后仍有剩余 rank 且未指定 `dp_replicate_size`，剩余 rank 会被自动填入 `dp_replicate_size`（L367-L369），乘积与 world size 仍不匹配才会落到末尾（L376）的另一条报错。`dp_replicate_size > 1` 会形成 HSDP 的复制维，而 Accelerate 禁止"pure DP + TP/CP"，也就是只开 replicate、不开 shard、却开 TP/CP 的组合。

把这些尺寸交给 Accelerate 之前，Axolotl 先把它们写进环境变量。[`setup_parallelism_envs()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/trainer.py#L625-L655) 除了写 size，还有两个副作用：CP 开启时设置 `ACCELERATE_ALLOW_CP_STANDALONE=true` 并把上游 CP prepare 换成 no-op；EP 开启时提前给 `ParallelismConfig` 打上 EP 补丁，让 `ep_size` 进入 mesh（纯 EP 且 `dp_shard_size <= 1` 时，`set_accelerate_parallelism_config` 保持 `False`，不会置位 `ACCELERATE_USE_PARALLELISM_CONFIG`）。

```python
# src/axolotl/utils/trainer.py:625-655（节选）
def setup_parallelism_envs(cfg):
    set_accelerate_parallelism_config = False
    if cfg.tensor_parallel_size and cfg.tensor_parallel_size > 1:
        set_accelerate_parallelism_config = True
        os.environ["PARALLELISM_CONFIG_TP_SIZE"] = str(cfg.tensor_parallel_size)
    if cfg.dp_shard_size and cfg.dp_shard_size > 1:
        set_accelerate_parallelism_config = True
        os.environ["PARALLELISM_CONFIG_DP_SHARD_SIZE"] = str(cfg.dp_shard_size)
    if cfg.dp_replicate_size and cfg.dp_replicate_size > 1:
        set_accelerate_parallelism_config = True
        os.environ["PARALLELISM_CONFIG_DP_REPLICATE_SIZE"] = str(cfg.dp_replicate_size)
    if cfg.context_parallel_size and cfg.context_parallel_size > 1:
        set_accelerate_parallelism_config = True
        os.environ["PARALLELISM_CONFIG_CP_SIZE"] = str(cfg.context_parallel_size)
        os.environ["ACCELERATE_ALLOW_CP_STANDALONE"] = "true"
        from axolotl.monkeypatch.accelerate.parallelism_config import patch_prepare_cp

        patch_prepare_cp()
    # ... EP patch
    if set_accelerate_parallelism_config:
        os.environ["ACCELERATE_USE_PARALLELISM_CONFIG"] = "true"
```

环境变量由 Accelerate 1.13.0 的 `ParallelismConfig.__post_init__()` 读取并补默认值；当 `ACCELERATE_USE_PARALLELISM_CONFIG=true` 时，`Accelerator.__init__()` 会创建一个 `ParallelismConfig()`，随后 `get_device_mesh()` 把 mesh 写进 `AcceleratorState`。这条路径与 `ModelLoader` 显式构造的那条路径会产生两个内容同源、对象不同的 mesh。

维度顺序由 Accelerate 的 [`_get_mesh()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/parallelism_config.py#L260-L272) 固定。它不按用户写 YAML 的顺序，也不按 `non_dp_dim_names` 的 `tp → cp` 顺序，而是先按一张 canonical order 表排序，再交给 PyTorch 的 `init_device_mesh()`：

```python
# accelerate/parallelism_config.py:260-272（v1.13.0）
def _get_mesh(self) -> tuple[tuple[int, ...], tuple[str, ...]]:
    mesh_dims = {parallelism: self._sizes[parallelism] for parallelism in self.active_mesh_dims}
    mesh_order = ["dp_replicate", "dp_shard", "cp", "sp", "tp"]
    sorted_items = sorted(
        mesh_dims.items(),
        key=lambda x: (mesh_order.index(x[0])),
    )
    return tuple(zip(*sorted_items))
```

而 [`build_device_mesh()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/parallelism_config.py#L211-L244) 在 `init_device_mesh()` 之后还有三步 flatten：把 DP 维合成为 `dp`，把 `dp_shard` 与 `cp` 合成为 `dp_shard_cp`，把 `dp_replicate`、`dp_shard`、`cp` 合成为 `dp_cp`。随后 [`fsdp_dim_names`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/parallelism_config.py#L157-L164) 会返回 `["dp_replicate", "dp_shard_cp"]`（没有 replicate 时就是 `["dp_shard_cp"]`），FSDP2 实际读取的就是这个组合名。**这一步是整套设计里最关键的隐含设计：有 CP 时，FSDP2 的分片组是 `dp_shard × cp`，不是单独的 `dp_shard`。**

Axolotl 的 [`patch_parallelism_config()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/parallelism_config.py#L85-L92) 会把 `_get_mesh()` 换成带 EP 的版本，维度顺序变成 `["ep", "dp_replicate", "dp_shard", "cp", "sp", "tp"]`；没有 EP 时它与上游结果一致。它还扩展了 `dp_shard_cp_dim_names`，让 EP 参与外层 FSDP 的 shard 语义，并把专家按 `dp_shard` 单独预包装。尽管本文以 FSDP/TP/CP 为主，但当前基线的 mesh 已从三轴 mesh 扩展为包含 EP 轴与专家预包装分支的结构。

以 8 卡、`dp_shard=2, cp=2, tp=2` 为例，`init_device_mesh()` 用 `torch.arange(8)` 的 row-major rank map 填充 `(2, 2, 2)` 的 mesh。这里 `torch.arange` 写在 CPU 上、形状与顺序直接决定 group 成员，源码见 PyTorch 的 [`init_device_mesh()`](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/torch/distributed/device_mesh.py#L1540-L1551)：

```python
# torch/distributed/device_mesh.py:1540-1551（v2.11.0，节选）
layout = _MeshLayout(tuple(mesh_shape), suffix_product(tuple(mesh_shape)))
with torch.device("cpu"):
    rank_map = torch.arange(layout.numel(), dtype=torch.int)
device_mesh = DeviceMesh(
    device_type=device_type,
    _layout=layout,
    _rank_map=rank_map,
    mesh_dim_names=mesh_dim_names,
)
```

代入 `(dp_shard=2, cp=2, tp=2)` 之后，rank 与坐标的对应关系以及从源码推出来的通信组如下：

| rank | dp_shard | cp | tp | 所在 TP 组 | 所在 CP 组 | 所在 FSDP 组（`dp_shard_cp`） |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 0 | 0 | 0 | 0 | [0,1] | [0,2] | [0,2,4,6] |
| 1 | 0 | 0 | 1 | [0,1] | [1,3] | [1,3,5,7] |
| 2 | 0 | 1 | 0 | [2,3] | [0,2] | [0,2,4,6] |
| 3 | 0 | 1 | 1 | [2,3] | [1,3] | [1,3,5,7] |
| 4 | 1 | 0 | 0 | [4,5] | [4,6] | [0,2,4,6] |
| 5 | 1 | 0 | 1 | [4,5] | [5,7] | [1,3,5,7] |
| 6 | 1 | 1 | 0 | [6,7] | [4,6] | [0,2,4,6] |
| 7 | 1 | 1 | 1 | [6,7] | [5,7] | [1,3,5,7] |

<div align="center">
  <img src="./pics/nd-devicemesh-topology.svg" alt="8 卡 DeviceMesh 拓扑图：按 (dp_shard=2, cp=2, tp=2) row-major 排列，展示横向 TP 组、纵向 CP Ring 组、跨 CP 展平的 FSDP2 dp_shard_cp 组与 DataLoader batch 共享关系" width="100%">
</div>

这张表与上图解释了三个常见直觉为什么是错的。第一，CP 组不是相邻的 `[0,1]`、`[2,3]`：TP 是最后一维，rank 连续变化最快，固定 `(dp_shard, tp)` 后沿 `cp` 取，所以得到 `[0,2]`、`[1,3]`。第二，FSDP 组不是 `[0,4]`、`[1,5]`，因为 `dp_shard` 被 `flatten` 进 `dp_shard_cp`，于是 `tp=0` 的四个 rank `[0,2,4,6]` 一起分片。第三，mesh 的维度顺序是语义，不是标签：`DeviceMesh.__getitem__` 支持按名字切 submesh，`mesh_3d["dp","cp"]` 与 `mesh_3d["cp","dp"]` 会得到不同排列。

最后看数据侧。Accelerate 的 [`prepare_data_loader()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/data_loader.py#L1119-L1155) 在拿到 `torch_device_mesh` 后，会把 `process_index` 除以 `tp_size * cp_size`，把 `num_processes` 改成 `dp_shard * dp_replicate`，也就是 TP/CP 组内 rank 拿到同一 batch，只有 FSDP/DP rank 之间才拿不同 batch。Axolotl 另外在 `normalize_config()` 里把 `cfg.batch_size` 乘上有效 DP 大小，两处逻辑互为呼应。**mesh 本身不搬运任何 tensor，它只为 TP 加载、FSDP2 分片、CP ring 与 DataLoader 提供语义化的 rank 分组；显存与通信变化均来自这些消费者。**

---

## 四、TP：在 `from_pretrained` 里按 `tp_plan` 切层，`lm_head` 默认会 all-gather

Mesh 建好之后，第一个消费它的是模型加载。Axolotl 在 [`_build_model()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/model.py#L884-L889) 里只做四件事：传 `tp_size`、把 `tp_plan` 固定成 `"auto"`、把 `self.device_mesh` 传进去、把不兼容的 `device_map` 删掉。

```python
# src/axolotl/loaders/model.py:884-889
if self.cfg.tensor_parallel_size > 1:
    self.model_kwargs["tp_size"] = self.cfg.tensor_parallel_size
    self.model_kwargs["tp_plan"] = "auto"
    self.model_kwargs["device_mesh"] = self.device_mesh
    if "device_map" in self.model_kwargs:
        del self.model_kwargs["device_map"]  # not compatible with `tp_plan`
```

Transformers 的 [`from_pretrained()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/modeling_utils.py#L4226-L4278) 会先弹掉 `tp_plan`、`tp_size`、`device_mesh` 三个参数，然后在 `tp_plan is not None or tp_size is not None` 时调用 `initialize_tensor_parallelism()`。之后，模型类自己的 `_tp_plan` 与配置里的 `base_model_tp_plan` 会在 `post_init` 阶段合并成一张"模块名到并行样式"的表。以 Llama 为例，配置里声明的是 q/k/v/gate/up 列切、o/down 行切，而 `LlamaForCausalLM` 又额外给 `lm_head` 指定了 `colwise_gather_output`：

```python
# transformers/models/llama/configuration_llama.py:49-57（v5.14.1）
base_model_tp_plan = {
    "layers.*.self_attn.q_proj": "colwise",
    "layers.*.self_attn.k_proj": "colwise",
    "layers.*.self_attn.v_proj": "colwise",
    "layers.*.self_attn.o_proj": "rowwise",
    "layers.*.mlp.gate_proj": "colwise",
    "layers.*.mlp.up_proj": "colwise",
    "layers.*.mlp.down_proj": "rowwise",
}

# transformers/models/llama/modeling_llama.py:431
_tp_plan = {"lm_head": "colwise_gather_output"}
```

`colwise` 与 `rowwise` 的区别，用源码里的 hook 来解释最清楚。列切把权重沿输出维（`dim=-2`）切开，前向时输入保持完整，每个 rank 用本地权重算出输出的一部分；如果 `gather_output=True`，输出再 all-gather 回完整张量。行切把权重沿输入维（`dim=-1`）切开，前向时输入是已经切好的 shard，各 rank 先算局部输出，再用 all-reduce 求和并加回 bias。对应的实现就是 `_prepare_input_fn` / `_prepare_output_fn` 里的三次集合通信，源码见 [`ColwiseParallel`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/integrations/tensor_parallel.py#L715-L743) 与 [`RowwiseParallel`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/integrations/tensor_parallel.py#L872-L903)：

```python
# transformers/integrations/tensor_parallel.py:715-743（v5.14.1，节选）
class ColwiseParallel(TensorParallelLayer):
    def _prepare_input_fn(self, mod, inputs, device_mesh):
        input_tensor = inputs[0] if inputs else inputs
        return all_reduce_backward(input_tensor, device_mesh)

    def _prepare_output_fn(self, mod, outputs, device_mesh):
        if self.gather_output:
            return all_gather(outputs, device_mesh)
        return outputs

# transformers/integrations/tensor_parallel.py:872-903（节选）
class RowwiseParallel(TensorParallelLayer):
    def _prepare_output_fn(self, mod, outputs, device_mesh):
        outputs = all_reduce_forward(outputs, device_mesh)
        if hasattr(mod, "_bias") and mod._bias is not None:
            outputs = outputs + mod._bias
        return outputs
```

于是 TP 的通信边界就落在一个个线性层上：q/k/v/gate/up 是列切，输出维度被切成 `out/tp`，不需要立刻归约，但反向时要对输入梯度做一次 all-reduce；o/down 是行切，需要在前向把局部结果 all-reduce 成完整输出。TP 组只在 `tp` 维内通信，与 FSDP 组、CP 组彼此正交。

`lm_head` 的 `colwise_gather_output` 是一个关键例外。它意味着 `lm_head.weight` 虽然按词表维切成 `V/tp`，但普通 forward 的输出会再 all-gather 成完整的 `[B, S, V]` 返回；保存模型时，Transformers 也会在 `_tp_size is not None` 时调用 [`gather_state_dict_for_save()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/modeling_utils.py#L3590-L3592)，把 TP shard 拼回完整权重。用 Qwen3-8B 的数字算一笔账：`lm_head.weight` 是 `[151936, 4096]`，bf16 约 1.16 GiB，TP=2 后每 rank 约 0.58 GiB；但 `S=8192` 时的完整 logits 是 `[1, 8192, 151936]`，bf16 约 2.32 GiB，all-gather 之后每张卡都要持有这份完整 logits。**TP 省下的是最后那一层的权重，不是 loss 输出的 logits；真正把 logits 拿掉的是 CCE 或 Liger FLCE，详见另篇 [loss 与优化器文章](../axolotl-loss-optimizer/readme.md)。**

TP 的边界也需要提前说清。Axolotl 在 [`loaders/utils.py`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/utils.py#L139-L148) 里拒绝 `tie_word_embeddings=True` 的模型开 TP；Qwen3-8B 恰好是 `tie_word_embeddings=false`，所以示例能跑。schema 里 [`tensor_parallel_size`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/config.py#L1125-L1130) 的描述仍写着"Only supported with DeepSpeed AutoTP"，但主路径已经走 Transformers 原生 TP，DeepSpeed AutoTP 只是另一条在 validation 里改写 DeepSpeed JSON 的兼容路径，读配置时不要被描述误导。当前 TP 的 e2e 测试[还被 skip](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/tests/e2e/multigpu/test_tp.py#L17-L19)，原因是 tied weights；CP 的 e2e 也[因 `ring_flash_attn` 与 transformers 的 import 问题被 skip](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/tests/e2e/multigpu/patched/test_sp.py#L102-L104)，这意味着 TP/CP 组合目前主要靠单测和人工验证兜底。

---

## 五、FSDP2：prepare 时沿 `fsdp_dim_names` 分片，加载时用 rank0/meta 降峰值

与 TP 不同，FSDP2 不在 `from_pretrained()` 里切参数。模型加载阶段只负责把权重放到正确的设备上，真正的 `fully_shard()` 发生在 Trainer/Accelerate 的 prepare 阶段。Axolotl 在模型加载前注册了 [`patch_parallelism_config()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/parallelism_config.py#L180-L198) 和 [`patch_accelerate_fsdp2()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/fsdp2.py#L970-L974)：前者改写 mesh 语义，后者把 `accelerate.accelerator.fsdp2_prepare_model` 和 `accelerate.Accelerator.get_state_dict` 换成 Axolotl 自己的实现。它们的注册点在 [`_apply_fsdp_patches()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/patch_manager.py#L437-L460)。

FSDP2 prepare 的第一步是选 shard mesh。它没有用整个 mesh，而是按 `parallelism_config.fsdp_dim_names` 切片：

```python
# src/axolotl/monkeypatch/accelerate/fsdp2.py:614-624（节选）
fsdp2_kwargs = {
    "reshard_after_forward": fsdp2_plugin.reshard_after_forward,
    "offload_policy": fsdp2_plugin.cpu_offload,
    "mp_policy": fsdp2_plugin.mixed_precision_policy or MixedPrecisionPolicy(),
    "mesh": (
        mesh[tuple(accelerator.state.parallelism_config.fsdp_dim_names)]
        if mesh is not None
        else None
    ),
}
```

在 8 卡三维示例里，`fsdp_dim_names` 是 `["dp_shard_cp"]`，而 `dp_shard_cp` 是 `dp_shard` 与 `cp` 的 flatten。于是 `tp=0` 的四个 rank `[0,2,4,6]` 一起做 FSDP shard，`tp=1` 的 `[1,3,5,7]` 一起做 FSDP shard；TP 组内的 rank 处于不同 `dp_shard_cp` 组中的相同分片序号位置，各自持有同一线性层不同 TP 半区对应的那一份权重分片，而 CP 组内 rank 则彼此分担同一 TP 半区的参数分片。这正是前文说的"FSDP 组不是 `[0,4]`"的物理含义：`dp_shard_cp` 把 CP 维度也折进了 shard 组。

选好 mesh 之后，[`fsdp2_prepare_model()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/fsdp2.py#L758-L778) 会先判断模型里是否有 bitsandbytes 的 `Params4bit`，再决定是否把模型临时搬到 `meta` 设备，最后对匹配 auto wrap policy 的子模块和整个模型调用 `fully_shard`：

```python
# src/axolotl/monkeypatch/accelerate/fsdp2.py:758-778（节选）
        if auto_wrap_policy is not None:
            for module in get_module_children_bottom_up(model)[:-1]:
                if is_peft_model and isinstance(module, LoraLayer):
                    module_log_bias_mismatch = _process_lora_module_for_fsdp(
                        module, fsdp2_kwargs
                    )
                    log_bias_dtype_mismatch |= module_log_bias_mismatch
                if auto_wrap_policy(module) and not isinstance(module, FSDPModule):
                    fully_shard(module, **fsdp2_kwargs)

        fully_shard(model, **fsdp2_kwargs)

    if fsdp2_plugin.cpu_ram_efficient_loading:
        fsdp2_load_full_state_dict(
            accelerator, model, original_sd, offload_to_cpu=offload_to_cpu
        )
```

为什么把"模型搬到 meta"和"rank0 广播"放在一起？因为 `cpu_ram_efficient_loading=True` 时，Axolotl 在模型加载阶段就让 rank0 用 `device_map="cpu"` 加载真实权重，其他 rank 用 `device_map="meta"`，避免每个 rank 都在 CPU 上复制一份完整模型，见 [`ModelLoader._build_model()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/model.py#L891-L914)：

```python
# src/axolotl/loaders/model.py:904-914
            if (
                self.cfg.tensor_parallel_size <= 1
                and self.cfg.fsdp_config.cpu_ram_efficient_loading
                and self.cfg.fsdp_version == 2
            ):
                # setting device_map for TP is not supported
                local_rank = int(os.getenv("LOCAL_RANK", "0"))
                if local_rank == 0:
                    self.model_kwargs["device_map"] = "cpu"
                else:
                    self.model_kwargs["device_map"] = "meta"
```

注意条件里的 `tensor_parallel_size <= 1`：TP 与这条 rank0/meta 路径不叠加，因为 `tp_plan` 不兼容 `device_map`。这也解释了为什么 TP+FSDP2 组合下，模型加载的显存峰值策略与纯 FSDP2 不同。

进入 prepare 后，`fsdp2_prepare_model()` 会把非 rank0 的 meta 模型先 `to("meta")`（已经是 meta），再 `fully_shard`，然后由 [`fsdp2_load_full_state_dict()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/fsdp2.py#L142-L160) 逐参数从 rank0 分发：DTensor 参数走 `distribute_tensor(..., src_data_rank=0)`，普通参数走 `dist.broadcast`，最后 `load_state_dict(..., assign=True)`。这里有两条值得记住的边界：一是 `Params4bit`（QLoRA）不会走"搬到 meta 再 shard"的优化，因为 `torch` 操作会丢失原始参数类，代价是 QLoRA + FSDP2 可能保留更高的 VRAM 峰值；二是当前基线新增了 EP 分支，纯 EP 的专家参数不从 rank0 广播，而是各 rank 加载自己的 slice，避免把 EP 语义广播成"所有 rank 都有同一批专家"。EP 的细节不在本篇展开，但读这个函数时要知道它不是只有一条路径。

保存侧是另一条链。[`get_state_dict()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/fsdp2.py#L406-L433) 在 FSDP2 分支里遍历 `model.state_dict()`，对每个 DTensor 调 `full_tensor()`，由 rank0 收 CPU 张量，并在每个参数后 `barrier()`：

```python
# src/axolotl/monkeypatch/accelerate/fsdp2.py:406-433（节选）
    elif self.is_fsdp2:
        from torch.distributed.tensor import DTensor

        state_dict = {}
        sharded_state_dict = model.state_dict()
        is_rank_zero = torch.distributed.get_rank() == 0
        for param_name, param in sharded_state_dict.items():
            if param.is_cpu:
                param = param.to(torch.device("cuda"))

            if isinstance(param, DTensor):
                param = param.full_tensor()

            if is_rank_zero:
                state_dict[param_name] = param.cpu()
            del param
            torch.distributed.barrier()
        del sharded_state_dict
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
```

为避免 caching allocator 同时保留多份 gather buffer，循环内对每个参数 gather 后立即执行 `del param` 与 `barrier()`，循环结束后再统一释放 `sharded_state_dict` 并调用 `gc.collect()` 与 `torch.cuda.empty_cache()`；代价则是逐参数 `full_tensor()` 加 barrier，大模型保存时的串行成本和 rank0 CPU 内存峰值都不小。这部分和 `state_dict_type`、`final_state_dict_type`、DCP merge 的关系，详见另篇 [loss 与优化器文章](../axolotl-loss-optimizer/readme.md)。

---

## 六、CP：切序列发生在 forward pre-hook，而不是 DataLoader

TP 切的是层内参数，FSDP2 切的是参数状态，CP 要解决的是另一件事：一条 8K 或 500K 的序列，单卡放不下它的激活与 attention 中间量。**CP 的设计选择是让 DataLoader 仍然把完整 batch 发给同一 CP 组的所有 rank，再由模型 forward 的 pre-hook 把序列切成 `[B, S/cp]`。** 这个选择决定了 CP 的接入点：它不是一个 dataloader 参数，也不是 Accelerate 的 `sp_size`，而是 Axolotl 自己的 [`SequenceParallelContextManager`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L170-L253)。

DataLoader 先把"同组拿同一 batch"这件事做掉，依据是 Accelerate 的这段逻辑：

```python
# accelerate/data_loader.py:1142-1155（v1.13.0，节选）
            submesh_fsdp_size = 1
            submesh_dp_size = 1
            submesh_tp_size = 1
            submesh_cp_size = 1
            if "tp" in torch_device_mesh.mesh_dim_names:
                submesh_tp_size = torch_device_mesh["tp"].size()
            if "cp" in torch_device_mesh.mesh_dim_names:
                submesh_cp_size = torch_device_mesh["cp"].size()
            if "dp_replicate" in torch_device_mesh.mesh_dim_names:
                submesh_dp_size = torch_device_mesh["dp_replicate"].size()
            if "dp_shard" in torch_device_mesh.mesh_dim_names:
                submesh_fsdp_size = torch_device_mesh["dp_shard"].size()
            process_index = process_index // (submesh_tp_size * submesh_cp_size)
            num_processes = submesh_fsdp_size * submesh_dp_size
```

这解释了为什么同一个 CP 组的 rank 会先各自拿到完整 `[B,S]`，然后才在模型里被切成不同片段。也正因为如此，Axolotl 必须把上游的 CP prepare 路径关掉：Transformers 的 [`Trainer._prepare_context_parallel_inputs()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L2223-L2246) 会在 training step 里再切一次，而 Axolotl 已经在自己的 hook 里切过了。于是 [`patch_prepare_cp()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/accelerate/parallelism_config.py#L284-L310) 同时把 `Accelerator._prepare_cp` 和 `Trainer._prepare_context_parallel_inputs` 换成 no-op，源码注释写的是 `# prevent double CP partition`；`AxolotlTrainer` 还按 `is_cp_active()` 再覆写了一次同名方法（[`_prepare_context_parallel_inputs`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/base.py#L453-L460)），两层互为兜底。此外，Transformers v5.14.1 的 torch CP 路径仅接受 SDPA attention，而 Axolotl 的 CP 主路径走的是 flash attention + ring-flash-attn，这也是它不能直接复用上游 CP prepare 的原因之一。

训练前，[`execute_training()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/train.py#L213-L228) 在 `context_parallel_size > 1` 时进入 `SequenceParallelContextManager`，把 `trainer.accelerator.torch_device_mesh` 交给它，并把 `gather_outputs` 设为"RL 类型是否为 GRPO 或 EBFT"。进入 context 时，manager 先注册 ring group 与 attention patch，再注册 forward pre-hook 和两个 post-hook。pre-hook 把 positional args 映射成 kwargs 后，调用 [`apply_sequence_parallelism()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L24-L167)：

```python
# src/axolotl/utils/ctx_managers/sequence_parallel.py:135-167（节选）
    # Slice batch for sequence parallel
    for key in batch:
        if not isinstance(batch[key], torch.Tensor) or batch[key].dim() <= 1:
            continue

        # Split in sequential fashion and grab this rank's chunk
        if batch[key].size(1) == total_seq_len:
            batch[key] = (
                batch[key].chunk(local_world_size, dim=1)[local_rank].contiguous()
            )
        elif key == "logits_to_keep":
            batch[key] = (
                batch[key].chunk(local_world_size, dim=0)[local_rank].contiguous()
            )

        # Handle num_items_in_batch
        if "num_items_in_batch" in batch:
            local_valid_tokens = (batch["labels"] != -100).sum()
            cp_group = get_ring_attn_group()
            global_valid_tokens = local_valid_tokens.clone()
            # we use AVG instead of SUM as using sum seems to scale down the loss by over-accounting the number of tokens
            dist.all_reduce(global_valid_tokens, op=dist.ReduceOp.AVG, group=cp_group)
            global_valid_tokens = int(global_valid_tokens.item())

            batch["num_items_in_batch"] = (
                global_valid_tokens * gradient_accumulation_steps
            )
```

在切分之前，函数还会做三件事：首先是 `position_ids` 处理，代码使用单一 `if/else`（[`sequence_parallel.py:54-63`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L54-L63)），仅当 `position_ids` 存在且 `batch_size == 1` 时调用 `update_ring_attn_params()` 把 `position_ids` 转成 `cu_seqlens` 交给 ring attention，其余情况（包括 `batch_size > 1` 且原本带有 `position_ids`）都会用 `0..S-1` 覆盖 `batch["position_ids"]`；其次，若 `logits_to_keep` 为整数，会转为对应本 rank 切片的布尔掩码；第三，序列长度不能整除时，按 `min(local_world_size, 64)` 的倍数在右侧 pad，`labels` 用 `-100` 填充，其他张量用 0。切分本身是连续的序列 chunk，所有 `dim > 1` 且第二维等于总长度的张量都会沿 `dim=1` 切成 `cp_size` 份。这就是为什么 CP 的输入是"连续 chunk"，也为后文 `zigzag`/`stripe` 的接入难度埋了伏笔。

`num_items_in_batch` 的修正逻辑有一个值得留意的源码结构：该块位于 `for key in batch` 循环内部（[`sequence_parallel.py:151-165`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L151-L165)），只要求当前张量满足 `dim() > 1`，不限于 `size(1) == total_seq_len`。由于 `batch["labels"]` 在同一循环中被原地切分（L141-L144），在 `"labels"` 之前的迭代统计的是完整序列 `[B, S]` 的有效 token 数，从 `"labels"` 开始的迭代才统计本地分片 `[B, S/cp]` 的有效 token 数。因此这段 `all_reduce(AVG)` 不仅在同一次 forward 中被重复执行多次，其最终写入值还依赖字典遍历顺序，既产生冗余通信，也存在隐性状态不一致风险。

post-hook 分两类：[`sequence_parallel_post_hook()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L290-L303) 只在 `gather_outputs=True` 时把 `dim > 1` 的输出拼回完整序列并去掉 padding；[`eval_loss_correction_post_hook()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L305-L341) 则始终注册，在 eval 时用本地有效 token 数对 loss 做加权 all-reduce，避免"某些 rank 没有有效 label"导致全局 loss 算错。输出 gather 的 [`AllGatherWithGrad`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L359-L444) 在前向先 all-gather shape、再 all-gather tensor 并沿 `dim=1` 拼接，反向不做 reduce-scatter，而是直接从完整梯度里切出本 rank 的 slice。普通 SFT 的 `gather_outputs` 为 `False`，logits 只以本地 `[B, S/cp]` 存在；GRPO 与 EBFT 因为后续需要完整输出，才把输出拼回全长，这一步会把 CP 在 logits 侧节省的显存部分吃回来。

最后是 ring attention 的注入。`SequenceParallelContextManager._register_ring_attn()` 把 `device_mesh=self.device_mesh` 与 `context_parallel_dim=("cp",)` 传给 [`register_ring_attn_from_device_mesh()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/ring_attn/patch.py#L159-L211)，后者切出 CP submesh、调用 `get_group()` 得到 process group 并写入模块级全局 `RING_ATTN_GROUP`，再根据 `ring_attn_func` 替换 Transformers 的 flash attention 入口。`ring_attn_func` 在切片函数里不参与计算（[docstring 也写了 currently unused](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L37-L43)），但它决定 attention 后端。模块级 `RING_ATTN_GROUP` 与全局 patch 在 [`__exit__()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L238-L244) 时只移除 hooks，不做 un-patch，源码里包含 `TODO(djsaunde): Un-patch attention and accelerate functions`。

---

## 七、Ring attention：负载均衡与显存曲线如何反过来约束 CP 策略

CP 把序列切开之后，MLP 与 logits 这类逐 token 的计算可以局部完成，但 attention 不行：本地 Q 必须看见全局 K/V。`ring-flash-attn` 的两种主路径给出了两套不同的答案，Axolotl 当前的配置只开放了这两条。

### 7.1 `batch_ring`：K/V 沿环流动，causal 计算天然不均

非 sample packing 时默认走 `batch_ring`，见 [`ring_flash_attn_forward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/ring_flash_attn.py#L7-L67)。每个 rank 持有本地 Q/K/V，K/V 沿 CP ring 逐跳传递，每拿到一个 block 就做一次 FlashAttention，再用 log-sum-exp 把局部输出合并。核心循环里有一行决定负载均衡的条件：

```python
# ring_flash_attn/ring_flash_attn.py:26-63（v0.1.7，节选）
    for step in range(comm.world_size):
        if step + 1 != comm.world_size:
            next_k, next_v = comm.send_recv_kv(k, v)

        if not causal or step <= comm.rank:
            params = get_default_args(_flash_attn_forward).copy()
            params.update(
                {
                    "q": q,
                    "k": k,
                    "v": v,
                    ...
                    "causal": causal and step == 0,
                }
            )
            outputs = _flash_attn_forward(**params)
            ...
            out, lse = update_out_and_lse(out, lse, block_out, block_lse)

        if step + 1 != comm.world_size:
            comm.wait()
            k, v = next_k, next_v
```

`step <= comm.rank` 是整件事的钥匙：step 0 时所有 rank 都算本地块，之后 step 越大、只有 rank 足够大的 rank 才能看见那块 K/V。4 个 rank 时，kernel 调用数依次约 1、2、3、4；8 个 rank 时是 1 到 8。通信轮数仍然是 `P-1`（每轮所有 rank 都参与 K/V 的 P2P），但计算量从非 causal 的每 rank `P` 个 block，变成 causal 下总量 `P(P+1)/2` 个 block、最慢 rank `P` 个 block。用数字说：`P=4` 时总 block 从 16 降到 10，最大 rank 与平均值的比是 `4 / 2.5 = 1.6`；`P=8` 时总数从 64 降到 36，比值是 `8 / 4.5 ≈ 1.78`。**step 的结束时间由最慢的 rank 决定，所以通信轮数没有减少，低 rank 只是把计算换成了等待。**

反向比前向更重。[`ring_flash_attn_backward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/ring_flash_attn.py#L70-L154) 同时建了两个 `RingComm`：一个继续旋转 K/V、重放前向的可见块，另一个把各 rank 产生的 dK/dV 贡献送回原 owner。forward 的 `P-1` 轮 K/V P2P 之外，backward 还有 `P-1` 轮 K/V 重放与 `P` 轮 dK/dV，且 `dq/dk/dv` 先累积到 fp32，最后 `return dq.to(torch.bfloat16), next_dk.to(q.dtype), next_dv.to(q.dtype)` 里对 `dq` 的 bf16 强转是硬编码的，非 bf16 训练时要特别检查。显存曲线的正确读法是：**CP 把每 rank 的激活、Q/K/V、logits 按 `S/P` 缩小，但不会消除 ring 的接收 buffer、fp32 的 online-softmax 累积量与反向 block buffer。** 它省的是"随序列线性增长"的那部分，而不是把 attention 变成零额外显存。

<div align="center">
  <img src="./pics/ring-attention-timeline.svg" alt="batch_ring (P=4, causal=True) 前向计算与通信时间线：展示 step <= rank 的有效计算对角线、高步数下的低 rank 等待气泡，以及反向双环通信与 zigzag 均衡调度的对比" width="100%">
</div>

### 7.2 `varlen_llama3`：sample packing 下的 all-gather 与 reduce-scatter

sample packing 时一个 `[1, S]` 序列里拼了多条样本，attention 需要按样本边界做 varlen causal，`ring_attn_func` 的默认值因此从 `batch_ring` 变成 `varlen_llama3`（[校验里的默认选择](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1733-L1754)）。这条路径不沿环传 K/V，而是按 `heads_k_stride` 把 KV heads 分块，每块在 CP 组内 all-gather 成完整序列，再对 dK/dV 做 reduce-scatter，源码见 [`llama3_flash_attn_varlen_forward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/llama3_flash_attn_varlen.py#L84-L120) 与 [`llama3_flash_attn_varlen_backward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/llama3_flash_attn_varlen.py#L186-L217)：

```python
# ring_flash_attn/llama3_flash_attn_varlen.py:84-120（v0.1.7，节选）
    nheads = q.shape[1]
    total_k, nheads_k, head_dim = k.shape
    assert nheads_k % heads_k_stride == 0

    world_size = dist.get_world_size(process_group)
    kv_buffer = torch.empty(
        (2, total_k * world_size, heads_k_stride, head_dim),
        dtype=k.dtype,
        device=k.device,
    )
    kv_buffer_copy = torch.empty_like(kv_buffer)
    ...
    comm.all_gather(kv_buffer_copy[0], k_0)
    comm.all_gather(kv_buffer_copy[1], v_0)

    for i in range(0, nheads_k, heads_k_stride):
        comm.wait()
        kv_buffer, kv_buffer_copy = kv_buffer_copy, kv_buffer
        if i < nheads_k - heads_k_stride:
            # all_gather the next kv slice
            ...
            comm.all_gather(kv_buffer_copy[0], send_k)
            comm.all_gather(kv_buffer_copy[1], send_v)
        q_i = q[:, i * nheads // nheads_k : (i + heads_k_stride) * nheads // nheads_k]
        k_i = kv_buffer[0][local_k_slice]
        v_i = kv_buffer[1][local_k_slice]
```

前向是"每个 KV head block 两次 all-gather"，反向是"每个 block 两次 all-gather + 两次 reduce-scatter"。这里的形状值得算一下：Qwen3-8B 有 8 个 KV heads、`head_dim=128`，取 `S=8192`、`cp=2`，本地 K/V 的总大小约 16 MiB；而 `kv_buffer` 的序列维是 `total_k * world_size`，也就是完整序列，单 buffer 在 `heads_k_stride=8` 时约 32 MiB，双 buffer 约 64 MiB，是本地 K/V 的四倍；把 stride 降到 1，双 buffer 只有约 8 MiB，但 all-gather 的次数变成 8 倍。**`heads_k_stride` 直接权衡通信次数与常驻 buffer 大小：stride 越大，all-gather 次数越少，double buffer 占用越高**；schema 的描述说"更大值占更多内存、可能更快"，与源码的 buffer 形状是一致的。sample packing + CP 还强制 `micro_batch_size=1`，这条约束来自 `ring-flash-attn`，也在 `check_context_parallel_size()` 里直接报错。

把第四至第七节的张量形状、集合通信与显存账汇总到同一张图里，可以看到 TP、FSDP2 与 CP 在 Qwen3-8B 示例中的正交作用面：

<div align="center">
  <img src="./pics/tensor-shard-axes.svg" alt="Qwen3-8B 三维并行下的张量形状与集合通信变换：并列展示 TP 线性层与 lm_head 的 AllReduce/AllGather、FSDP2 沿 dp_shard_cp=4 的分片与重分片，以及 CP pre-hook 切分与 varlen_llama3 双缓冲显存占用" width="100%">
</div>

### 7.3 `zigzag` / `stripe`：能缓解 causal 不均，但 Axolotl 还没接

既然 `batch_ring` 的 causal 负载不均来自"连续 chunk + 低 rank 少算"，下游 `ring-flash-attn` 提供的 `zigzag` 与 `stripe` 就是针对它的调度优化。`zigzag` 让每个 rank 同时持有序列首尾的两段，例如 4 个 rank 把 8 个块分成 `C0+C7`、`C1+C6`、`C2+C5`、`C3+C4`；这样即使 `step > rank`，低 rank 也能用后半段 query 去算可见的另一部分，而不再空等。它的前向在 `step == 0` 算本地完整块，之后按 `step <= rank` 把 `q` 的前半段（或后半段 `q1`）拿去与不同 K/V 块做非 causal attention，再把结果写回对应 slice，源码见 [`zigzag_ring_flash_attn_forward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/zigzag_ring_flash_attn.py#L60-L80)：

```python
# ring_flash_attn/zigzag_ring_flash_attn.py:60-80（v0.1.7，节选）
    for step in range(comm.world_size):
        if step + 1 != comm.world_size:
            next_k, next_v = comm.send_recv_kv(k, v)

        if step == 0:
            block_out, block_lse = forward(q, k, v, causal=True)
            out, lse = update_out_and_lse(out, lse, block_out, block_lse)
        elif step <= comm.rank:
            k0 = k[:, :block_seq_len]
            v0 = v[:, :block_seq_len]
            block_out, block_lse = forward(q, k0, v0, causal=False)
            out, lse = update_out_and_lse(out, lse, block_out, block_lse)
        else:
            block_out, block_lse = forward(q1, k, v, causal=False)
            out, lse = update_out_and_lse(
                out,
                lse,
                block_out,
                block_lse,
                slice_=(slice(None), slice(block_seq_len, None)),
            )
```

`stripe` 则把 token 按 stripe 交错分给 rank，每个 step 都执行 attention；当 `step > rank` 时它使用 `q[:, 1:]` 与 `k[:, :-1]` 的 shifted causal 计算，避免直接看见未来 token（[`stripe_flash_attn_forward()`](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/ring_flash_attn/stripe_flash_attn.py#L29-L101)）。两种后端都**要求输入 layout 本身就是 zigzag 或 stripe**：下游测试里的 `extract_local` 明确把本地切片定义成 `chunk(2 * world_size)` 后再首尾拼接（[zigzag 测试](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/test/test_zigzag_ring_flash_attn_func.py#L9-L14)），或 `split(world_size)` 后按 rank 取列（[stripe 测试](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/test/test_stripe_flash_attn_func.py#L9-L14)）。Axolotl 当前的 `apply_sequence_parallelism()` 是连续 chunk，`labels`、`position_ids`、`attention_mask`、`logits_to_keep`、输出 gather 与反向切片全都假设连续顺序，所以不能只把 enum 注释取消就切换。

当前 Axolotl 的接线状态与之对应：[`RingAttnFunc`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/enums.py#L178-L186) 只启用 `varlen_llama3` 与 `batch_ring`，`batch_zigzag`、`batch_stripe` 在 enum 里被注释掉；batch adapter 的 [`RING_ATTN_FUNC_MAPPING`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/ring_attn/adapters/batch.py#L35-L39) 同样只映射 `BATCH_RING`；[`sequence_parallel.py`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L22-L23) 顶部包含 `TODO(djsaunde): implement zigzag, stripe patterns here`。下游 [README 的 benchmark 表](https://github.com/zhuzilin/ring-flash-attention/blob/070fd7746ce66c16222aac035d931d3c0ac65bc8/README.md#L78-L104) 显示 batch API 的 fwd+bwd 在 8×H800 上 basic ring 为 10.4 iter/s、zigzag 17.4、stripe 16.0，8×A100 上分别为 6.2、10.6、9.75，但这些是 `ring-flash-attn` 自己的 benchmark，不是 Axolotl 的 e2e 结果，不能直接拿来当"改个配置就能快 60%"的依据。要接入至少需要改五处：启用 enum、补齐 adapter mapping、按 backend 选择 layout、同步 permutation 到 `labels`/`position_ids`/`mask`/loss 边界、为输出 gather 与反向实现 inverse permutation，并补一组 loss parity 的 GPU e2e。

### 7.4 CP 策略怎么选：把上面的账压成一张表

| 场景 | 建议 | 依据与代价 |
| --- | --- | --- |
| 长序列 SFT + sample packing | `ring_attn_func` 用默认 `varlen_llama3`，`micro_batch_size: 1` | packing 下 attention 需要按样本边界；KV head block 的 all-gather/reduce-scatter 换更规整的 varlen 调用，`heads_k_stride` 控制 buffer 峰值 |
| 长序列 SFT、非 packing | 默认 `batch_ring` | 连续切分最省布局成本；causal 下最慢 rank 承担 P 个 block，cp 越大不均越明显 |
| 想要 batch causal 的负载均衡 | 目前不能只靠配置 | `batch_zigzag`/`batch_stripe` 未接入；需要 layout-aware 的切分与 gather，不是换 kernel 名 |
| 跨节点 CP | 先确认 `cp` 组是否跨慢链路 | ring 每层每 step 做 P2P；若 `dp_shard_cp` 把 CP 折进 FSDP 组，参数 all-gather 也会跨同一批 rank |
| GRPO/EBFT + CP | 注意 `gather_outputs=True` | 输出会 all-gather 回完整序列，logits 侧 CP 收益被部分抵消；且 GRPO + SP + Liger loss 被显式禁止 |
| 短序列（如 2K） | 优先考虑 FSDP/TP，不必上 CP | activation 随 S 的下降有限，而 ring 每层通信与 buffer 恒定存在 |
| 显存卡在 logits 而非 attention | 先看 loss 侧（CCE/Liger），再决定 CP | CP 让 logits 随 `S/P` 下降，CCE 让它根本不被物化；两者可以叠加，但要先算清通信 |

---

## 八、组合并行边界的失败模式

启用五个并行维度后，绝大多数"看起来能跑"的错误都会在启动或第一个 step 暴露，但暴露的位置各不相同。校验的集中入口在 [`check_context_parallel_size()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1633-L1754) 与 [`check_tensor_parallel_optimizer()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1775-L1782)，支持矩阵则在 [`docs/nd_parallelism.qmd`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/docs/nd_parallelism.qmd#L109-L129)。下面这张表按"配置 → 实际行为 → 失败/风险"整理，便于对照日志定位。

| 配置/组合 | 源码行为 | 失败或风险 |
| --- | --- | --- |
| 维度乘积不等于 world size | `_get_parallel_config_kwargs()` 在最后检查 `remaining_world_size` | 启动时报 `parallelisms incompatible`；若用户漏写 `dp_shard_size`，剩余 rank 会被自动吸收，可能和预期不同 |
| pure DDP + TP/CP | Accelerate `ParallelismConfig` 拒绝 `dp_replicate>1, dp_shard==1, tp/cp>1` | 配置校验/初始化报错；需要改成 FSDP + TP/CP |
| TP + `tie_word_embeddings=True` | Axolotl 在 `loaders/utils.py` 抛错 | Qwen3-8B 可开、Qwen2.5-0.5B 这类 tied 模型不可开；e2e 测试也因此 skip |
| CP 但没有 flash attention / 没装 `ring_flash_attn` | `check_context_parallel_size()` 要求 flash 系 attention，并 import `ring_flash_attn` | 直接报错；`use_glm_dsa_kernels` 是唯一豁免，因为它自带 CP attention |
| CP + sample packing + `micro_batch_size > 1` | `check_context_parallel_size()` 报错 | 必须 `micro_batch_size: 1` |
| `ring_attn_func: batch_zigzag` / `batch_stripe` | enum 未启用 | `RingAttnFunc(...)` 报错；schema 描述里仍列着这两个名字，属于描述滞后 |
| CP + GRPO + Liger loss | `check_grpo_liger_sequence_parallel()` 报错 | 必须关掉一个；GRPO + async_grpo + sequence_parallel 也互斥 |
| TP + `paged_adamw_8bit`/`adamw_8bit`/`adamw_bnb_8bit` | `check_tensor_parallel_optimizer()` 报错 | 换 optimizer 或关 TP |
| FSDP1 + parallel config | `ModelLoader` 在 `fsdp_version != 2` 时关闭 `use_parallel_config` | 仍可能走旧 FSDP 路径，但拿不到 ND mesh；新配置应直接 FSDP2 |
| TP + `device_map` | `_build_model()` 删掉 `device_map`，`cpu_ram_efficient_loading` 的 rank0/meta 分支也要求 `tensor_parallel_size <= 1` | 不要指望 TP + rank0/meta loading 同时生效 |
| 多机 rank 拓扑 | 没有节点感知重排，mesh 只按 global rank 的 row-major 填充 | 若 launcher 的 rank 不是节点内连续，TP 组可能跨节点，性能骤降但功能不报错 |
| `dp_shard_cp` 跨节点 | FSDP 组包含 CP 维度 | 参数 all-gather 范围扩大；与 ring 的每层通信共享 rank，性能取决于互联与 wrapper 粒度 |
| 进程内多次训练 | attention/accelerate patch 都是进程级全局替换，`__exit__` 不恢复 | 同进程切换并行模式或跑测试可能串状态；当前测试只覆盖部分 patch 的恢复 |
| 关键 e2e | TP、CP 的 multigpu e2e 都被 skip | 三维组合的损失、保存与 resume 缺少 CI 保护 |
| CP + 保存 | `AxolotlTrainer._save()` 在 CP 下把 state dict 张量 `detach().cpu()` | 避免 safetensors 的 storage 指针问题，但保存时 CPU 内存峰值上升；与 FSDP 保存叠加时见另篇 [loss 与优化器文章](../axolotl-loss-optimizer/readme.md) |

这些边界里有两类值得单独强调。第一类是**校验阶段就会拒绝**的组合（tied embeddings、sample packing 批大小、GRPO+Liger、TP+bnb optimizer），错误信息通常足够直白，读源码时只需确认校验发生在 `load_cfg()` 的哪个位置。第二类是**能启动但语义与预期不符**的组合：省略 `dp_shard_size` 时剩余 rank 会自动归入 `dp_shard_size`（FSDP），显式指定 `dp_shard_size` 后若仍有剩余 rank 且未指定 `dp_replicate_size`，剩余 rank 会被自动归入 `dp_replicate_size`（[`distributed.py:365-369`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/distributed.py#L365-L369)）；`dp_shard_cp` 让 FSDP 组跨过 CP；输出 gather 让 GRPO 的 logits 回到完整序列。它们不会制造一条红色报错，却会改变显存曲线与通信范围，这是读 ND 并行源码时真正花时间的地方。

另外，当前基线的 `docs/nd_parallelism.qmd` 支持矩阵把"FSDP + TP + CP"标为支持，同时把 EP 组合单列，与源码已加入的 `expert_parallel_size` mesh 轴、EP 补丁与纯 EP 分支方向一致。[`pyproject.toml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/pyproject.toml#L13-L23) 约束了 `torch>=2.11.0,<=2.12.1`、`transformers==5.14.1`、`accelerate==1.13.0`；阅读本文请以此基线为准。

---

## 九、来源与核验边界

本文分析基于 Axolotl [`c8440999d34f0b4a2c4f4383f4fd84067c9aba44`](https://github.com/axolotl-ai-cloud/axolotl/tree/c8440999d34f0b4a2c4f4383f4fd84067c9aba44) 及对应固定版本的上游依赖源码：`ring-flash-attn` `v0.1.7`（[`070fd7746ce66c16222aac035d931d3c0ac65bc8`](https://github.com/zhuzilin/ring-flash-attention/tree/070fd7746ce66c16222aac035d931d3c0ac65bc8)）、Accelerate `v1.13.0`（[`e6ee1337014f6f97c3cf58f806aa28a0109f09a5`](https://github.com/huggingface/accelerate/tree/e6ee1337014f6f97c3cf58f806aa28a0109f09a5)）、Transformers `v5.14.1`（[`a08ace4bbd97e721c98751deec37d87b026acadc`](https://github.com/huggingface/transformers/tree/a08ace4bbd97e721c98751deec37d87b026acadc)）与 PyTorch `v2.11.0`（[`70d99e998b4955e0049d13a98d77ae1b14db1f45`](https://github.com/pytorch/pytorch/tree/70d99e998b4955e0049d13a98d77ae1b14db1f45)）。

本文所有结论均基于固定 commit 源码推导与按张量形状计算的理论值，未在 GPU 上运行 `qwen3-8b-fsdp-tp-cp.yaml` 或测量显存、吞吐与 loss parity。表中的 rank 分组、通信组与 block 数量来自 mesh 构建代码、canonical order、row-major 排列与 ring 循环条件；1.16 GiB 的 `lm_head` 权重、2.32 GiB 的 logits、`heads_k_stride` 的 buffer 大小按 Qwen3-8B 的 `vocab_size=151936`、`hidden_size=4096`、8 个 KV heads、`head_dim=128`、`S=8192`、bf16 与 `cp=2` 做形状估算；`ring-flash-attn` 的 10.4 / 17.4 / 16.0 等数字引自该仓库 README 的 8×H800 benchmark，仅用于说明下游 backend 的设计方向。若在集群上部署三维组合，建议先用小模型跑一次带日志的 smoke test，重点打印 `mesh_dim_names`、`mesh.shape` 与 ring group ranks。

最后补充两处文档与源码差异提示：`docs/sequence_parallelism.qmd` 仍写着"data collator handles chunking"，但当前主路径已在 forward pre-hook 完成切分；跨版本排查时请优先按 commit 与函数名定位代码行号。

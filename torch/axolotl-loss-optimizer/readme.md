# Axolotl 的 loss、优化器与恢复语义：CCE、Liger FLCE、Distributed Muon 与 FSDP2 checkpoint

把 [`examples/alst/llama3-8b-fsdp2-alst.yaml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/examples/alst/llama3-8b-fsdp2-alst.yaml#L18-L38) 和 [`examples/qwen2/muon-pretrain-fsdp2.yaml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/examples/qwen2/muon-pretrain-fsdp2.yaml#L38-L68) 放在同一个终端里看，配置语义存在明显张力：前者把 `sequence_len` 写成 `500_000`、`context_parallel_size: 8`，还同时开着 CCE 和 `activation_offloading: legacy`；后者把 `optimizer: muon` 和 `fsdp_version: 2` 放在一起，想让一个需要"访问完整矩阵"的优化器跑在 FSDP2 的分片上；再往下是训练中途保存的 `checkpoint-*`，以及某个凌晨三点发现 resume 之后 optimizer 没有恢复的时刻。我最初把 CCE、Liger、Muon、resume 当成四个互不相关的省显存技巧，读完源码才发现它们围绕的是同一组对象：**loss 端的 logits 与梯度、optimizer 的完整矩阵语义、checkpoint 里 optimizer/scheduler/RNG 的状态**。每一个都在某个时刻接管一段状态，而边界分别写在 plugin、模型 forward、Trainer mixin 和 monkey patch 里。

先摆一笔账，说明为什么值得把这些边界读清楚。以 Qwen3-8B 为例，`vocab_size=151936`、`hidden_size=4096`。序列长度 8192 时，bf16 的完整 logits `[1, 8192, 151936]` 约 2.32 GiB，已经接近一份 8B 模型里单个大矩阵的量级；把序列拉到 500K，完整 logits 约 141.50 GiB，哪怕 CP=8 把每个 rank 的本地序列压到 62500，本地 logits 仍需约 17.69 GiB。而 `hidden_states` 在 500K 时只有约 3.81 GiB，`lse` 这种一维中间量只有约 1.91 MiB。**loss 端真正占显存的是 `[token, vocab]` 维度的 logits 张量，而不是 hidden states；所有 loss 优化都在设法绕开它，但它们绕开的方式、省的通信与能组合的并行维度并不一样。**

这也是这篇要回答的驱动问题：在大词表、CP/TP/FSDP2 组合下，loss 层的显存与通信账怎么算？CCE、Liger FLCE 与普通 CE 分别在哪一步截断、为什么互斥？Distributed Muon 在 FSDP2 下怎么正交化、状态放在哪？FSDP2 的 checkpoint 到底恢复了什么、又经常漏掉什么？并行拓扑本身已在 [Axolotl 的多维并行](../axolotl-parallelism/readme.md) 中展开；FSDP2 的基础机制见 [FSDP2 系统学习教程](../fsdp2/readme.md)；跨框架的优化器与 checkpoint 取舍可以参考 [训练后端横评](../../rlhf/training-backend-landscape/readme.md)。这篇只聚焦 loss、optimizer、checkpoint 与几个容易与它们混淆的显存开关。

路线图如下：

1. 先建立 loss 与显存的概念账本，分清 logits、LSE、hidden gradient 与参数状态；
2. 沿插件注册与模型加载顺序，读 CCE 与 Liger FLCE 如何替换 forward、如何与 TP/CP/FSDP2 交互；
3. 看 Distributed Muon 如何在 FSDP2 的 shard 上做"临时完整矩阵"的正交化，以及它的通信与状态边界；
4. 最后读 FSDP2 checkpoint/resume 的双格式语义，并把 gradient checkpointing、activation/layer offloading 与 MoE expert quantization 的边界摆到同一张表里。

照例感谢 Axolotl 社区把插件、patch 和测试留在公开仓库里；这篇里绝大多数 workaround 的原因都能在代码注释或 TODO 里找到出处。

---

## 一、账本：loss 到底多花了多少显存

先从最朴素的 causal LM 训练路径开始。模型主体输出 `hidden_states: [B, T, H]`，`lm_head` 把它投影成 `logits: [B, T, V]`，交叉熵再对每个 token 做 `logsumexp` 减去目标类别的 logit。对单个 token，loss 的代数式是

$$
\ell_i = \log\sum_{v=1}^{V} e^{z_{i,v}} - z_{i,y_i},\qquad z_{i,v} = h_i^\top W_v .
$$

当 `lm_head` 被 TP 沿词表维切成 `V/P` 后，每个 rank 只能算本地一段的 `logits`，于是需要把"全局 logsumexp"拆成 max 与 exp-sum 两步 all-reduce；反向时，每个 rank 对 hidden 的梯度贡献也要求一次 all-reduce。CCE 的 vocab-parallel 分支就是按这个公式组织的：**它没有消除最后那层矩阵乘法，只是不把 `[N, V]` 结果物化出来**，用 `lse: [N]` 与 target 对应的 `neg_dot: [N]` 代替。

| 对象 | shape | Qwen3-8B、S=8192、bf16 | S=500K、bf16 | 由谁产生 |
| --- | --- | ---: | ---: | --- |
| hidden states | `[1, S, 4096]` | 64.00 MiB | 3.81 GiB | 模型主体 |
| 完整 logits | `[1, S, 151936]` | 2.32 GiB | 141.50 GiB | 普通 `lm_head` + CE |
| CP=8 后的本地 logits | `[1, S/8, 151936]` | 0.29 GiB | 17.69 GiB | CP pre-hook 之后 |
| TP=2 的本地 logits shard | `[1, S, 75968]` | 1.16 GiB | 70.75 GiB | 仅当不回 gather |
| `lm_head.weight` | `[151936, 4096]` | 1.16 GiB | 1.16 GiB | 参数；TP=2 时每 rank 约 0.58 GiB |
| `lse`（fp32） | `[N]` | 32 KiB | 1.91 MiB | CCE forward |
| hidden gradient `dE` | `[N, H]` | 64.00 MiB | 3.81 GiB | CCE backward |

表中的数字都按 `2 bytes/bf16`、`4 bytes/fp32` 与 `N=B×S` 直接相乘得到，是形状口径的估算，不是运行时的 `nvidia-smi` 峰值；`S=500K` 时没有考虑分块、重算与 allocator 碎片，量级用于说明"logits 体积约为 hidden states 的 37 倍"这一关系。TP=2 那行还隐含一个前提：如果 `lm_head` 仍按 Transformers 的 `colwise_gather_output` 返回完整 logits，那么每张卡最终仍要持有 2.32 GiB 的完整 logits，本地 shard 的 1.16 GiB 并没有留在常驻显存里。这正是前一篇里"TP 省的只是 `lm_head` 权重，不是 loss 输出的 logits"那笔账的来源。

所以讨论"loss 优化"之前，先区分三类收益：**避免物化 logits**（CCE/Liger FLCE）、**把序列维变小**（CP，logits 随 `S/cp` 缩小）、**把参数/optimizer/激活换形态**（FSDP2、TP、quantization、offloading）。它们作用对象不同，可以叠加，但叠加后会互相改变边界，尤其是 TP 与 loss 插件、FSDP2 与 optimizer、checkpoint 与 offloading。

---

## 二、生命周期：四个接管点分别挂在哪个时机

先看两份配置文件里与本篇相关的字段。ALST 示例把长序列、CP、CCE 和 legacy offloading 放在一起，Muon 示例则是 FSDP2 加一个自定义 optimizer：

```yaml
# examples/alst/llama3-8b-fsdp2-alst.yaml:18-38（节选）
sequence_len: 500_000
min_sample_len: 200_000
sample_packing: true
tiled_mlp: true
context_parallel_size: 8
plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin
micro_batch_size: 1
gradient_checkpointing: true
activation_offloading: legacy

# examples/qwen2/muon-pretrain-fsdp2.yaml:38-68（节选）
optimizer: muon
learning_rate: 0.02
weight_decay: 0.01
fsdp_config:
  fsdp_version: 2
  fsdp_state_dict_type: FULL_STATE_DICT
  fsdp_transformer_layer_cls_to_wrap: Qwen2DecoderLayer
  fsdp_auto_wrap_policy: TRANSFORMER_BASED_WRAP
  fsdp_reshard_after_forward: true
```

这两份配置的共同点是：真正改变训练行为的字段，分别在**配置加载、插件预加载、模型 forward、Trainer 构建与保存**四个时机生效。[`load_cfg()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/cli/config.py#L232-L341) 的顺序是 `prepare_plugins` → `validate_config` → `prepare_debug_log` → `prepare_optim_env` → `normalize_config` → `plugin_set_cfg`；也就是说插件先登记、schema 再合并并校验，之后才把并行与 FSDP 配置写进环境变量。到模型加载时，[`ModelLoader.load()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/model.py#L177-L213) 的顺序又是 `apply_pre_model_load_patches` → `_apply_pre_model_load_setup` → `PLUGIN_MANAGER.pre_model_load` → `apply_post_plugin_pre_model_load_patches` → `_build_model`；CCE 与 Liger 的 forward patch 都发生在 `pre_model_load`，因此必须早于 `from_pretrained()`。FSDP2 的 `fully_shard` 更晚，发生在 Trainer/Accelerate prepare 阶段；优化器在 FSDP2 wrap 之前创建，再由 Accelerate 把参数引用切到 sharded 版本。

<div align="center">
  <img src="./pics/lifecycle-hooks.svg" alt="Axolotl 训练生命周期五个阶段的钩子顺序：配置加载、模型加载补丁、FSDP2 Prepare 与 Optimizer 切换、Step 循环及 Checkpoint 恢复" width="100%">
</div>

| 接管点 | 谁在执行 | 改了什么 | 关键时机 |
| --- | --- | --- | --- |
| CCE | `CutCrossEntropyPlugin.pre_model_load` + `ml-cross-entropy` fork | 模型类 `forward` 换成 `cce_forward`；训练时 `logits=None` | 模型 build 之前 |
| Liger FLCE | `LigerPlugin.pre_model_load` | 按模型类型分发 native/override/generic forward；替换部分 kernel | 模型 build 之前 |
| Distributed Muon | `TrainerBuilderBase._configure_optimizer` + `DistMuonOptimizerFactory` | 选择 factory、传 `device_mesh`、生成 Muon/AdamW 参数组 | Trainer 构建时；optimizer 在 FSDP2 wrap 前创建 |
| FSDP2 恢复/保存 | `patch_accelerate_fsdp2` + `CheckpointSaveMixin` + `RngLoaderMixin` | 替换 `fsdp2_prepare_model`/`get_state_dict`；保存失败降级告警；RNG 加载 | prepare、save、resume |
| offloading | `ActivationOffloadingMixin`、`LayerOffloadingMixin`、`PatchManager` | wrapper、每 step context、forward/backward hooks、全局 checkpoint patch | 模型加载与 Trainer 初始化 |
| MoE expert quant | `patch_moe_quantization_on_load` | 替换 Transformers `set_param_for_module`，加载期把 3D expert 参数换成量化 parametrization | `from_pretrained()` 填参期间 |

这张表也提示了一个阅读顺序：**先看谁在什么时候替换 forward，再看谁在什么时候包模型，最后看谁在什么时候读写 checkpoint**；顺序反了，很容易把"plugin 在模型加载前做的事"误认为"Trainer 每 step 做的事"。

---

## 三、Loss：普通 CE、CCE 与 Liger FLCE 各自接管哪一段

### 3.1 入口：CCE 与 Liger 都是插件，且四条 CE 路径互斥

Axolotl 没有把 loss 优化塞进 `AxolotlTrainer.compute_loss()`，而是让插件在模型加载前改模型 forward。CCE 的配置字段来自 [`CutCrossEntropyArgs`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/cut_cross_entropy/args.py#L28-L54)，它强制要求 `bf16` 或 `fp16`，并且禁止与 `chunked_cross_entropy` 同时开启；真正发起 patch 的是 [`CutCrossEntropyPlugin.pre_model_load()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/cut_cross_entropy/__init__.py#L87-L110)，它先检查 `AXOLOTL_CCE_FORK`、PyTorch 版本与外部包，再调用 `patch_llama_like()` 与 `cce_patch()`。

```python
# src/axolotl/integrations/cut_cross_entropy/args.py:28-54（节选）
class CutCrossEntropyArgs(BaseModel):
    cut_cross_entropy: Optional[bool] = True

    @model_validator(mode="before")
    @classmethod
    def check_dtype_is_half(cls, data):
        if data.get("cut_cross_entropy") and not (data.get("bf16") or data.get("fp16")):
            raise ValueError(
                "Cut Cross Entropy requires fp16/bf16 training for backward pass. "
                "Please set `bf16` or `fp16` to `True`."
            )
        return data

    @model_validator(mode="before")
    @classmethod
    def check_chunked_cross_entropy_not_set(cls, data):
        if data.get("chunked_cross_entropy"):
            raise ValueError("Cut Cross Entropy does not support chunked cross entropy. ...")
        return data
```

真正的"只能选一个"是在更上层的 schema 里做的。[`check_cross_entropy_conflicts()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1006-L1034) 把 `cut_cross_entropy`、`chunked_cross_entropy`、`liger_cross_entropy`、`liger_fused_linear_cross_entropy` 收集成四个开关，只要启用超过一个就报错：

```python
# src/axolotl/utils/schemas/validation.py:1006-1034（节选）
    @model_validator(mode="before")
    @classmethod
    def check_cross_entropy_conflicts(cls, data):
        ce_options = {
            "cut_cross_entropy": data.get("cut_cross_entropy"),
            "chunked_cross_entropy": data.get("chunked_cross_entropy"),
            "liger_cross_entropy": data.get("liger_cross_entropy"),
            "liger_fused_linear_cross_entropy": data.get(
                "liger_fused_linear_cross_entropy"
            ),
        }
        enabled_options = [k for k, v in ce_options.items() if v]
        if len(enabled_options) > 1:
            raise ValueError(
                f"Only one cross entropy optimization can be enabled at a time. ..."
            )
        return data
```

这两段代码共同确立了两项约束：第一，`cut_cross_entropy: true` 不是独立开关，没有在 `plugins` 里注册 `CutCrossEntropyPlugin` 时，它既不会进入 schema，也不会触发 `pre_model_load()`；第二，CCE、Liger CE、chunked CE 是互斥的替代路径，不能在同一轮训练里"叠加省显存"，比较它们必须做互斥实验。

### 3.2 普通 CE：Axolotl 的标准路径仍然回到 HF Trainer

如果不启用任何 loss 插件，[`AxolotlTrainer.compute_loss()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/base.py#L376-L451) 在做完 token 计数、Gemma 特例与 ORPO 分支后，直接调用 `super().compute_loss()`；HF Trainer 随后执行 `model(**inputs)`，模型 forward 物化完整 logits 并调用 `loss_function`。这条路径里 Axolotl 没有自己的 loss kernel，真正被消费的是模型标准输出。

```python
# src/axolotl/core/trainers/base.py:446-451
        return super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
```

因此判断 CCE 是否生效，不能只看 `AxolotlTrainer` 有没有 `cce` 字样，而要看最终训练模型的 `forward` 是否已经被替换成 `cce_forward`。这也是为什么 CCE 必须在 `from_pretrained` 之前 patch：一旦模型实例已经构建，类方法或实例方法的替换时机就可能错过 Trainer 的包装链路。

### 3.3 CCE：把 `[N, V]` 换成 `[N]` 的 LSE，并在 TP group 内还原 softmax

CCE 的内核不在 Axolotl 主仓库里。Axolotl 通过安装脚本固定了一个 fork，当前基线里写死的 revision 是 `5f0c7a7`，对应 commit [`5f0c7a7778b5b17d37738fae10065ed3034373af`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/tree/5f0c7a7778b5b17d37738fae10065ed3034373af)（[`scripts/cutcrossentropy_install.py`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/scripts/cutcrossentropy_install.py#L30-L32) 与 [插件 README](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/cut_cross_entropy/README.md#L20-L24) 也是同一版本）；`_check_requirements()` 还会检查外部包是否带有 `AXOLOTL_CCE_FORK` 标记，以免误装 Apple 原版。

```python
# src/axolotl/integrations/cut_cross_entropy/__init__.py:37-40
_CCE_INSTALL_MESSAGE = (
    "Please install Axolotl's fork of cut_cross_entropy with transformers support using "
    '`pip uninstall -y cut-cross-entropy && pip install "cut-cross-entropy[transformers] @ git+https://github.com/axolotl-ai-cloud/ml-cross-entropy.git@5f0c7a7"`'
)

# src/axolotl/integrations/cut_cross_entropy/__init__.py:86-110（节选）
    def pre_model_load(self, cfg):
        """Apply cut cross entropy before model loading if enabled."""
        if cfg.cut_cross_entropy:
            check_capability(...)
            self._check_requirements()
            self.patch_llama_like(cfg.model_config_type)
            from cut_cross_entropy.transformers.patch import cce_patch
            cce_patch(
                cfg.model_config_type,
                remote_model_id=cfg.base_model if cfg.trust_remote_code else None,
            )
```

`cce_patch()` 会按 `model_type` 找到对应的 forward patch；对于 `PATCH_FNS` 里没有的模型类型，Axolotl 会先塞一个实验性的 generic llama-like patch（[`patch_llama_like()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/cut_cross_entropy/__init__.py#L112-L158)）。以 Llama 为例，patch 后的 forward 在 labels 存在且 `_PATCH_OPTS.use_lce()` 为真时，跳过 `self.lm_head(...)`，直接把 hidden states、`lm_head.weight` 与 labels 交给 `apply_lce()`；训练分支里 `logits` 保持 `None`，只有无 labels 或非训练路径才重新计算 logits。源码见 [`cce_forward()`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/blob/5f0c7a7778b5b17d37738fae10065ed3034373af/cut_cross_entropy/transformers/llama.py#L62-L96)：

```python
# ml-cross-entropy@5f0c7a7:cut_cross_entropy/transformers/llama.py:62-96（节选）
    hidden_states = outputs.last_hidden_state
    loss = None
    logits = None

    slice_indices = (
        slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    )
    if _PATCH_OPTS is not None and _PATCH_OPTS.use_lce(labels, self.training):
        assert labels is not None
        loss = apply_lce(
            hidden_states[:, slice_indices, :],
            self.lm_head.weight,
            labels,
            _PATCH_OPTS,
            **kwargs,
        )
    else:
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        if labels is not None:
            loss = self.loss_function(
                logits=logits,
                labels=labels,
                vocab_size=self.config.vocab_size,
                **kwargs,
            )
    return CausalLMOutputWithPast(loss=loss, logits=logits, ...)
```

并行下真正改变分支走向的是 `lm_head.weight` 的张量类型（`DTensor` 还是普通 `Tensor`）。[`apply_lce()`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/blob/5f0c7a7778b5b17d37738fae10065ed3034373af/cut_cross_entropy/transformers/utils.py#L97-L165) 首先看它是不是 `DTensor`：如果是，就从 `c.device_mesh.get_group("tp")` 拿到 TP process group，用 `c.to_local()` 取本地词表 shard，并把该 rank 的 vocab 区间写进 `VocabParallelOptions`；如果参数带有 DeepSpeed ZeRO-3 的 `ds_id`，则记录原始参数对象，供 backward 前重新 gather。它没有从 Axolotl 配置里读 `tensor_parallel_size`，而是从 DTensor 自带的 mesh 里发现通信组。

```python
# ml-cross-entropy@5f0c7a7:cut_cross_entropy/transformers/utils.py:97-160（节选）
def apply_lce(e, c, labels, opts, bias=None, softcap=None, **loss_kwargs):
    ...
    if isinstance(c, DTensor):
        device_mesh = c.device_mesh
        vocab_dim = 0
        process_group = device_mesh.get_group("tp")
        placement = c.placements[vocab_dim]
        if isinstance(placement, Shard):
            vocab_size = c.size(vocab_dim)
            vocab_parallel_options = VocabParallelOptions.from_vocab(
                vocab_size,
                process_group,
                reduce_e_grad=True,
            )
            cce_kwargs["vocab_parallel_options"] = vocab_parallel_options
        c_local = c.to_local()
    else:
        c_local = c

    zero3_params: list[torch.nn.Parameter] = []
    if hasattr(c, "ds_id"):
        zero3_params.append(c)
    if bias is not None and hasattr(bias, "ds_id"):
        zero3_params.append(bias)
    if zero3_params:
        cce_kwargs["zero3_params"] = zero3_params

    loss = linear_cross_entropy(
        e, c_local, labels.to(e.device), bias=bias, shift=True, softcap=softcap, **cce_kwargs
    )
    if num_items_in_batch is not None:
        loss = loss / num_items_in_batch
    return loss
```

这里的触发条件只与"`lm_head.weight` 是否是带 Shard placement 的 DTensor，以及它的 mesh 里有没有 `tp` 维"有关，`cfg.fsdp_version == 2` 本身不会让 CCE 走 vocab-parallel 分支。FSDP2 负责的是参数在 FSDP 维度上的 shard/unshard；CCE 的 vocab-parallel 通信组边界始终是 TP group，不能把"开了 FSDP2"与"loss 已经 vocab-parallel"画等号。

TP 下 CCE 的 forward 只增加三次向量级 all-reduce，反向增加一次 hidden gradient all-reduce。[`vp_reduce_lse()`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/blob/5f0c7a7778b5b17d37738fae10065ed3034373af/cut_cross_entropy/vocab_parallel/utils.py#L47-L54) 为了数值稳定做了 max 与 sum 两次归约，[`vp_reduce_correct_logit()`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/blob/5f0c7a7778b5b17d37738fae10065ed3034373af/cut_cross_entropy/vocab_parallel/utils.py#L57-L65) 把所有 rank 上非零的 target logit 求和，[`vp_reduce_e_grad()`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/blob/5f0c7a7778b5b17d37738fae10065ed3034373af/cut_cross_entropy/vocab_parallel/utils.py#L68-L76) 把各 rank 对 hidden 的梯度贡献相加并保持 dtype：

```python
# ml-cross-entropy@5f0c7a7:cut_cross_entropy/vocab_parallel/utils.py:47-76（节选）
@torch.compile(fullgraph=True)
def vp_reduce_lse(vp_lse, pg):
    lse_max = vp_lse.clone()
    torch.distributed.all_reduce(lse_max, op=torch.distributed.ReduceOp.MAX, group=pg)
    lse = (vp_lse - lse_max).exp()
    torch.distributed.all_reduce(lse, group=pg)
    return lse_max + lse.log()

@torch.compile(fullgraph=True)
def vp_reduce_correct_logit(vp_correct_logit, pg, dtype=None):
    correct_logit = vp_correct_logit.to(dtype=dtype, copy=True)
    torch.distributed.all_reduce(correct_logit, group=pg)
    return correct_logit

@torch.compile(fullgraph=True)
def vp_reduce_e_grad(e_grad, pg):
    reduced_grad = e_grad.to(dtype=torch.float32, copy=True)
    torch.distributed.all_reduce(reduced_grad, group=pg)
    return reduced_grad.type_as(e_grad)
```

把形状代进去看通信量：`N=8192`、`H=4096`、TP=2、bf16 时，forward 三次 `[N]` 的 fp32 all-reduce 理论 payload 合计约 `3 × 32 KiB = 96 KiB`，backward 的 `dE` all-reduce 是 `[8192, 4096]` 的 bf16，约 64 MiB；作为对照，完整 logits 的 all-gather 在 `V=151936` 时是 2.32 GiB。**CCE 没有把通信降为零，而是把通信对象从 `[N, V]` 大矩阵换成了 `[N]` 向量与 `[N, H]` hidden 梯度**；CCE 本质上仍是用小规模向量与 hidden 梯度通信换取省掉 `[N, V]` 显存。这些数值是理论 payload，不含 NCCL 协议开销、chunk 拆分与图编译 buffer。

ZeRO-3 下的处理与 TP 不同。DeepSpeed 不一定会把 `lm_head.weight` 表达成 DTensor，而是给参数挂 `ds_id`；CCE 在 forward 只记录 `zero3_params`，真正需要完整权重是在 backward：进入 `GatheredParameters` 之后，再从参数对象读取完整权重并运行 `cce_backward_kernel`。也就是说，ZeRO-3 的 loss 层开销主要来自 backward 前 gather `lm_head`，而不是 forward 的全局 softmax 归约。当前 Axolotl 的主推并行组合是 FSDP2，但 CCE fork 保留了这条 DeepSpeed 兼容路径，读代码时不要把 `ds_id` 分支误当成 FSDP 分支。

### 3.4 CP 与 CCE：先在本地算 loss，再决定要不要拼回输出

CP 与 CCE 的组合可以简单理解为"一个切序列，一个切 logits"，但两者相交的地方有两个容易出错的点。第一，SFT 的 `gather_outputs` 默认是 `False`（[`execute_training()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/train.py#L213-L228) 只在 GRPO/EBFT 时置真），CP pre-hook 把 `[B,S]` 切成 `[B,S/cp]` 之后，CCE 直接在这个本地 chunk 上算 loss，因此两边的显存收益可以叠加：CP 把 hidden 的序列维切成 `S/cp`，CCE 则避免物化 logits。第二，GRPO 与 EBFT 的 `gather_outputs` 是 `True`，post-hook 会把输出 all-gather 回完整序列，logits 侧的 CP 收益会被部分抵消；这时 CCE 的 `logits=None` 也可能与下游对 logits 的假设冲突（GRPO + SP + Liger loss 被 schema 直接拒绝，原因之一就是这条组合没有打通）。

另一个相交点是 eval loss。CP pre-hook 在 eval 时会记录本地有效 token 数，并移除 `num_items_in_batch`，让模型按 mean reduction 算局部 loss；post-hook 再把 `loss × local_valid` 与 `local_valid` 在 CP group 内各自 SUM，得到全局加权平均，源码见 [`eval_loss_correction_post_hook()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/ctx_managers/sequence_parallel.py#L305-L341)。CCE 本身不影响这个修正，但如果你在 eval 路径上期待 `outputs.logits`，就会和训练一样遇到 `logits=None`；普通 CE 路径则不受此影响。

### 3.5 Liger FLCE：按模型类型分发的前向分支，且当前明确拒绝 TP

Liger FLCE 的目标与 CCE 类似：训练时不物化完整 logits，而是把 `hidden_states`、`lm_head.weight` 与 labels 交给 `LigerForCausalLMLoss` 或 `LigerFusedLinearCrossEntropyLoss`。它的入口同样是 [`LigerPlugin.pre_model_load()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/liger/plugin.py#L34-L103)，但分发逻辑比 CCE 复杂：先查外部 `liger_kernel` 的 `MODEL_TYPE_TO_APPLY_LIGER_FN`，命中 native 分支就按函数签名过滤参数后调用；Qwen3.5 / Qwen3.5 MoE 被 Axolotl 强制抽出来走本地 override，因为这两个模型还叠加了 gated RMSNorm 等本地 kernel；Jamba、DeepSeekV2 有各自的本地 forward；Gemma4 多模态分支会 warning 并跳过；最后才是实验性的 generic fallback。

```python
# src/axolotl/integrations/liger/plugin.py:105-146（节选）
        axolotl_override_liger_fn = {"qwen3_5", "qwen3_5_moe"}
        if (
            cfg.model_config_type in MODEL_TYPE_TO_APPLY_LIGER_FN
            and cfg.model_config_type not in axolotl_override_liger_fn
        ):
            apply_liger_fn = MODEL_TYPE_TO_APPLY_LIGER_FN[cfg.model_config_type]
            liger_fn_sig = inspect.signature(apply_liger_fn)
            kwargs = {}
            if "rope" in liger_fn_sig.parameters:
                ...
            if "cross_entropy" in liger_fn_sig.parameters:
                kwargs["cross_entropy"] = cfg.liger_cross_entropy
            if "fused_linear_cross_entropy" in liger_fn_sig.parameters:
                kwargs["fused_linear_cross_entropy"] = cfg.liger_fused_linear_cross_entropy
            ...
            apply_liger_fn(**kwargs)
        # ... 后续 elif 链：本地特殊模型与 generic fallback
```

generic fallback 的 [`lce_forward()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/liger/models/base.py#L18-L118) 在 `self.model(...)` 之后根据 `skip_logits` 决定是否调用 `self.lm_head`，默认在训练且有 labels 时跳过 logits，并调用 [`lce_maybe_trainable_lm_head()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/liger/models/base.py#L121-L156)。后者对 `lm_head` 做了两种处理：先判断是否为 PEFT 的 `ModulesToSaveWrapper` 并解包出局部变量 `lm_head = lm_head.modules_to_save.default`（第 130–131 行）；再判断 `lm_head` 是否为 FSDP1 的 `FullyShardedDataParallel`，若是则通过 `_FSDPForwardRedirection` 在 FSDP forward 语境内调用 loss，避免权重尚未 summon 时直接读取。这段代码存在两处需要注意的边界：**第一，第 136 行判断的是 FSDP1 的 wrapper 类型，不是 FSDP2 的 `FSDPModule`**，Liger 在 FSDP2 下的权重访问与数值正确性不能从这条分支直接推出；**第二，第 150 行在非 FSDP1 分支仍传入 `lm_head=self.lm_head` 而非第 131 行解包后的局部 `lm_head`**，当非 FSDP1 场景启用了可训练 `ModulesToSaveWrapper` 时，这会导致第 131 行的解包结果实际上没有生效。

```python
# src/axolotl/integrations/liger/models/base.py:121-156（节选）
def lce_maybe_trainable_lm_head(
    self, hidden_states, hidden_size, labels, shift_labels, **loss_kwargs
):
    lm_head = self.lm_head
    if PEFT_AVAILABLE and isinstance(lm_head, ModulesToSaveWrapper):
        lm_head = lm_head.modules_to_save.default

    if isinstance(lm_head, FullyShardedDataParallel):
        return _FSDPForwardRedirection()(
            lm_head,
            _liger_for_causal_lm_loss,
            lm_head.module,
            hidden_states,
            hidden_size,
            labels,
            shift_labels,
            **loss_kwargs,
        )

    return _liger_for_causal_lm_loss(
        lm_head=self.lm_head,
        hidden_states=hidden_states,
        hidden_size=hidden_size,
        labels=labels,
        shift_labels=shift_labels,
        **loss_kwargs,
    )
```

Liger 与 TP 的关系在配置层就被截断了：[`LigerArgs`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/liger/args.py#L95-L122) 的 validator 明确禁止 `tensor_parallel_size > 1` 与 `liger_fused_linear_cross_entropy` 同开，`liger_rms_norm` 也与 TP 互斥；而 CCE fork 反而专门实现了 vocab-parallel loss。这一点决定了两者的选型边界：**要 TP + 大词表 loss 并行，当前可用的组合是 CCE；Liger FLCE 的舞台是单卡/FSDP2 下的前向融合与 kernel 替换，不是 TP 下的 loss 并行。** 另外，`liger_use_token_scaling` 不是另一个 loss 算法，它只是对 FLCE 的 function/class 做包装，强制 `use_token_scaling=True`；`liger_cross_entropy` 只替换 CE 而不融合 `lm_head`，也不能与 FLCE 同开。Qwen3.5 MoE 的 override 还保留了 router 的 [`load_balancing_loss_func`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/integrations/liger/models/qwen3_5_moe.py#L96-L109)，说明"Liger loss"不等于"只算一个交叉熵"。

<div align="center">
  <img src="./pics/loss-vram-layout.svg" alt="Qwen3-8B 下普通 CE、CCE Vocab-Parallel 与 Liger FLCE 的显存布局、通信量与并行边界对比" width="100%">
</div>

| 维度 | 普通 CE | CCE | Liger FLCE |
| --- | --- | --- | --- |
| 生效方式 | 模型原生 forward | 插件 + `cce_patch` 替换 forward | 插件 + native/override/generic 分发 |
| 训练时 logits | 物化 `[B,S,V]` | `logits=None` | `logits=None`（训练分支） |
| 与 TP 组合 | 支持；`lm_head` 默认 gather 完整 logits | 支持；fork 的 vocab-parallel 用 TP group | 配置层拒绝 `tensor_parallel_size > 1` |
| 与 FSDP2 组合 | 由 FSDP2 管参数 | 由 FSDP2 管参数，CCE 只读 DTensor 的 TP 维 | 由 FSDP2 管参数；本地 forward 直接读 `lm_head.weight`，FSDP2 兼容性未在源码里覆盖完整 |
| 与 ZeRO-3 组合 | 支持 | backward 用 `GatheredParameters` 重取权重 | 没有 Axolotl 自建 ZeRO-3 loss collective，依赖下游 |
| 模型覆盖 | 全部 | `PATCH_FNS` 覆盖的模型 + 实验性 generic | Liger native registry + 本地特殊模型 + 实验性 generic |
| 额外语义 | 无 | 要求 bf16/fp16；禁止 chunked CE | MoE 保留 aux loss；`use_token_scaling` 是附加参数 |
| 互斥 | 与其余三者互斥 | 与其余三者互斥 | 与其余三者互斥 |

---

## 四、Distributed Muon：在 FSDP2 的 shard 上做"临时完整矩阵"的正交化

### 4.1 配置到工厂：`optimizer: muon` 不一定就是 DistMuon

Axolotl 的 schema 允许 `optimizer: muon`（见 [`CustomSupportedOptimizers`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/enums.py#L83-L93)），但 validation 会拒绝两种错误组合：Muon 与 DeepSpeed 不兼容；Muon 如果与 FSDP 同用，必须 `fsdp_version: 2`。真正决定走本地 Muon 还是 Distributed Muon 的，是 builder 里 [`_configure_optimizer()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/builders/base.py#L314-L329) 中 `build_parallelism_config(cfg)` 是否返回了 `device_mesh`：

```python
# src/axolotl/core/builders/base.py:314-329（节选）
            if self.cfg.optimizer == "muon":
                _, device_mesh = build_parallelism_config(self.cfg)

                if device_mesh is not None:
                    from axolotl.contribs.mit.muon.dist_muon import (
                        DistMuonOptimizerFactory,
                    )

                    optimizer_cls = DistMuonOptimizerFactory
                    optimizer_kwargs["device_mesh"] = device_mesh
                else:
                    from axolotl.contribs.mit.muon import (
                        MuonOptimizerFactory,
                    )

                    optimizer_cls = MuonOptimizerFactory
```

这带来一个很容易误判的行为：单卡或没有并行配置时写 `optimizer: muon` 得到的是本地 Muon；只有 `build_parallelism_config()` 返回 mesh 时才会选 `DistMuonOptimizerFactory`。Muon 与 FSDP1、DeepSpeed 的组合由 [`check_muon_deepspeed_fsdp()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L889-L903) 拒绝，但 TP + Muon 并没有在 Axolotl 的 validation 里被显式挡住。外部 `dist_muon` 的 docstring 写得很直接："tensor parallelism is not currently supported. only 1d data parallel sharding is supported"；初始化时如果传入多维 DeviceMesh 会直接报错，多个 sharded dimension 会抛 `NotImplementedError`，shard 维度不能被 world size 整除时会在 step 里触发断言。也就是说，**这是一个 1D `dp_shard` 路径的优化器，不是 N-D 并行优化器**；想和 TP/CP 组合时要先确认 `dist_muon` 的约束，而不是只看 Axolotl 的 schema。

DistMuon 的源码不在 Axolotl 主仓库，而由 `axolotl-contribs-mit==0.0.6` 这个固定版本的 [sdist](https://files.pythonhosted.org/packages/f5/d7/6e3154627508b94dff912280935af8e1afa72883074d2e51e75c7efa2bb3/axolotl_contribs_mit-0.0.6.tar.gz) 提供（[`pyproject.toml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/pyproject.toml#L71-L73) 中与 `axolotl-contribs-lgpl==0.0.7` 并列）。本文对 `dist_muon.py` 的引用来自该 sdist 的 `axolotl/contribs/mit/muon/dist_muon.py`，行号以 `0.0.6` 为准；由于它没有公开的 GitHub 仓库，这里不生成 GitHub commit 链接，可直接通过上方 PyPI sdist URL 与版本号 `0.0.6` 核对。

### 4.2 为什么 optimizer 先创建，step 时却能看到 DTensor

FSDP2 下 optimizer 的创建顺序和直觉相反：Transformers 的 [`_prepare_for_training()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L1568-L1594) 在 FSDP2 时把 `delay_optimizer_creation` 置为 `False`，先 `create_optimizer()`，再把 model 和 optimizer 一起交给 `accelerator.prepare()`；Accelerate 在 prepare 里调用 `fsdp2_prepare_model()` 后，会为每个旧参数建立到新 sharded 参数的映射，并调用 [`fsdp2_switch_optimizer_parameters()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/utils/fsdp_utils.py#L557-L585) 原地替换 optimizer 的参数引用（[调用点](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/accelerator.py#L1735-L1760)）。DistMuon 在创建时可以只看到原始参数，但等到 `step()` 执行时，它拿到的已经是 DTensor shard。

```python
# accelerate/utils/fsdp_utils.py:574-585（v1.13.0，节选）
    accessor_mapping[DTensor] = "_local_tensor"
    try:
        for param_group in optimizer.param_groups:
            param_group["params"] = [mapping[p.data_ptr] for p in param_group["params"]]
    except KeyError:
        raise KeyError(
            "A parameter in the optimizer couldn't be switched to its sharded version. ..."
        )
```

这段代码解释了一个常见疑问："Muon 不是先创建的吗，怎么更新的是 DTensor？"答案是 Axolotl 没有自己切参数引用，而是依赖 Accelerate 的 FSDP2 prepare 语义；Axolotl 的 patch 只替换了 `fsdp2_prepare_model` 与 `get_state_dict` 等函数，未改动 optimizer 参数切换。如果某次升级 Accelerate 改变了 prepare 内部流程，DistMuon 看到的参数形态就可能变化，这是它和其他 patch 共同承担的上游耦合风险。

### 4.3 一次 step：两次 all-to-all 与一次本地 Newton-Schulz

DistMuon 的参数分组把"适合矩阵正交化的参数"和"不适合的参数"分开。工厂遍历 `opt_model.named_parameters()`：如果参数名以 `modules_to_save.default.weight` 结尾，或包含 `embed_tokens`、`lm_head`，就放进 AdamW 的 `embeddings` 组；`ndim < 2` 的参数也走 AdamW；其余二维及以上参数按是否需要 weight decay 放进 Muon 组。工厂优先从 DeviceMesh 中抽取 `device_mesh["dp_shard"]` 作为通信组，然后构造 `DistMuon(..., distributed_mesh=distributed_mesh, ...)`（sdist 中 `dist_muon.py:602-696`）。

一次 Muon step 的核心，是把"每个 rank 拥有所有矩阵的一块"转成"每个 rank 临时拥有一个完整矩阵"：先按 shape/sharding/dtype 把参数分批（batch size 等于 world size），对每个 batch 依次做 pre-orthogonalize、第一次 all-to-all 聚合、Newton-Schulz、切分、第二次 all-to-all 发回，最后做 post-update。

```python
# dist_muon.py:370-407（axolotl-contribs-mit==0.0.6，节选）
    if shard_dim is not None:
        assert len(X) == world_size, "batch size must equal world_size"
        ...
        single_matrix_shards = [torch.empty_like(u) for u in U]

        work = dist.all_to_all(
            single_matrix_shards, U, group=process_group, async_op=True
        )
        yield
        work.wait()

        single_matrix = torch.cat(single_matrix_shards, dim=shard_dim)
        single_matrix = muon_update_newton_schulz(
            single_matrix,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
        )

        single_matrix_shards = [
            x.contiguous()
            for x in torch.tensor_split(single_matrix, world_size, dim=shard_dim)
        ]
        work = dist.all_to_all(
            U, single_matrix_shards, group=process_group, async_op=True
        )
        yield
        work.wait()
```

<div align="center">
  <img src="./pics/dist-muon-step-flow.svg" alt="Distributed Muon 在 FSDP2 1D dp_shard 下的参数分组、两次 all_to_all 与单 rank 本地 Newton-Schulz 显存流转" width="100%">
</div>

用数字看这笔通信与显存账：假设 FSDP2 的 `dp_shard` world size 是 8，一个线性层权重是 `[11008, 4096]`，fp32 状态约 172 MiB，bf16 参数约 86 MiB；shard 到 8 个 rank 后，每 rank 的 fp32 状态约 21.5 MiB。step 时，各 rank 通过第一次 all-to-all 分别拼出一个完整的 `[11008, 4096]` 矩阵，各自做一次 Newton-Schulz，再把正交化结果切回 8 份发回。**每个矩阵的完整副本只在负责它的单个 rank 上临时出现（batch 内 8 个矩阵分摊到 8 个 rank 并行处理），而不是 8 个 rank 同时复制同一份矩阵；代价是每个矩阵 batch 两次 all-to-all，以及各 rank 在 step 内的单矩阵峰值。** 如果参数不是矩阵 sharded 而是多个矩阵组成一个 batch，代码会改为每个 rank 正交化一个矩阵再 all-gather；如果 batch 只有 1 个矩阵，则完全本地执行。

DistMuon 的通信仅发生在 optimizer step，与 FSDP2 梯度同步及 forward/backward 通信分离。它的状态是惰性初始化的：第一次看到参数时创建 `momentum = torch.zeros_like(param)`，param 是 DTensor 时状态也随 shard 存放；AdamW fallback 还会创建 `variance`（`dist_muon.py:156-163` 中 `state[param]` 仅保存 `momentum` 与 AdamW 的 `variance`，而步数 `step` 存在 `param_group["step"]`，见 323 行）。显存收益来自"参数、梯度、optimizer state 都保持 shard"，但 optimizer state 的保存与恢复并不因此自动变简单：如果 checkpoint 里没有存下 optimizer state，Muon 的 `momentum` 以及 AdamW 分组的 `variance` 与 `group["step"]` 在 resume 后都会丢失。

---

## 五、FSDP2 checkpoint resume：训练恢复和发布保存不是同一种格式

### 5.1 两个 state dict 类型，决定中间保存与最终保存

FSDP 相关配置里最重要的两个字段是 [`fsdp_config.state_dict_type`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/fsdp.py#L45-L56) 与 `fsdp_config.final_state_dict_type`（YAML 示例中常见的旧写法 `fsdp_state_dict_type` 会由 [`check_fsdp_config_kwargs_prefix()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1085-L1103) 剥离 `fsdp_` 前缀并映射到 `fsdp_config.state_dict_type`）。前者控制训练过程中 `checkpoint-*` 的模型与 optimizer 格式，后者只允许在训练结束前的最终保存时覆盖一次；最终保存优先读 `final_state_dict_type`，否则回退到 `state_dict_type`。`FULL_STATE_DICT` 会把参数聚合到 rank0 再写普通权重文件；`SHARDED_STATE_DICT` 则把每个 rank 的 shard 用 PyTorch Distributed Checkpoint（DCP）写到 `pytorch_model_fsdp_0/` 与 `optimizer_0/` 两个目录。

| 场景 | `FULL_STATE_DICT` | `SHARDED_STATE_DICT` |
| --- | --- | --- |
| 中间 checkpoint 权重 | rank0 写 `pytorch_model_fsdp.bin`（以及 HF 权重） | 各 rank 写 DCP shard 到 `pytorch_model_fsdp_0/` |
| 中间 checkpoint optimizer | rank0 写 `optimizer.bin` | 各 rank 写 `optimizer_0/` |
| scheduler | 普通 `scheduler.pt` | 普通 `scheduler.pt` |
| RNG | `rng_state_{rank}.pth`（多进程）或 `rng_state.pth` | 同左 |
| Trainer 状态 | `trainer_state.json` | `trainer_state.json` |
| 最终保存 | `trainer.save_model()` 直接写 HF 权重 | `trainer.save_model()` 不写普通权重，需从最近 checkpoint 的 `pytorch_model_fsdp_0/` merge |

这些行为一半在 Transformers/Accelerate，一半在 Axolotl 的 [`save_trained_model()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/train.py#L262-L354)。当最终 `state_dict_type` 是 `SHARDED_STATE_DICT` 时，`trainer.save_model()` 其实不会直接生成普通 HF 权重（[`save_model()` 只在 FULL_STATE_DICT 下写权重](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L3801-L3805)），Axolotl 会先打一条提示，再尝试从最近 checkpoint 的 `pytorch_model_fsdp_0/` 自动 merge 到 `output_dir/merged`，必要时把 PEFT 的 `model*` 重命名为 `adapter_model*`。

```python
# src/axolotl/train.py:327-354（节选）
    if trainer.is_fsdp_enabled or cfg.fsdp_config:
        if cfg.fsdp_config or cfg.fsdp:
            if cfg.fsdp_config.final_state_dict_type:
                state_dict_type = cfg.fsdp_config.final_state_dict_type
            else:
                state_dict_type = cfg.fsdp_config.state_dict_type
            trainer.accelerator.state.fsdp_plugin.set_state_dict_type(state_dict_type)
        trainer.save_model(cfg.output_dir)  # only handles FULL_STATE_DICT
        if state_dict_type == "SHARDED_STATE_DICT":
            checkpoint_dir = determine_last_checkpoint(cfg, update=False)
            if (
                not (Path(cfg.output_dir) / "model.safetensors.index.json").exists()
                and checkpoint_dir
            ):
                from axolotl.cli.merge_sharded_fsdp_weights import merge_fsdp_weights
                fsdp_dir = Path(checkpoint_dir) / "pytorch_model_fsdp_0"
                merged_path = str(Path(cfg.output_dir) / "merged")
                merge_fsdp_weights(checkpoint_dir=str(fsdp_dir), output_path=merged_path)
```

自动 merge 的输入是"最近一个 `checkpoint-*` 下的 `pytorch_model_fsdp_0/`"，而不是 `output_dir` 本身；如果训练配置关闭了中间保存，或者 `save_strategy` 没有产生 checkpoint，这段自动 merge 会因缺失输入而无法执行。手动 CLI 的顺序则相反，它先看 `output_dir/pytorch_model_fsdp_0`，找不到再找最近 checkpoint。`merge_fsdp_weights()` 用 `FileSystemReader` + `no_dist=True` 读 DCP，把张量转成 bf16 后按 5GB 分片写 safetensors；它只合并模型权重，不恢复 optimizer/scheduler。

### 5.2 中间保存：optimizer/scheduler 的失败被降级成 warning

中间 checkpoint 的入口是 [`AxolotlTrainer._save_checkpoint()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/base.py#L866-L921)。它先处理一个窄分支：FSDP2 + 量化 base（`NVFP4Tensor` / `Float8Tensor` / `MXTensor`）的 PEFT run，DCP 会因为 DTensor 子类无法验证 global plan 而失败，于是 Axolotl 只 gather adapter，尽量再把 optimizer/scheduler/RNG/trainer state 写进去；如果这些保存也失败，只 warning `adapter-only and not resumable`。绝大多数配置走普通分支：`super()._save_checkpoint()` 先 `save_model()`，再在 `not save_only_model` 时调用 `_save_optimizer_and_scheduler()`、`_save_scaler()` 与 `_save_rng_state()`，最后写 `trainer_state.json`（对应 Transformers 的 [`_save_checkpoint()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L3100-L3118)）。

FSDP 下 `_save_optimizer_and_scheduler()` 会调用 Accelerate 的 [`save_fsdp_model()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/utils/fsdp_utils.py#L103-L158) 与 [`save_fsdp_optimizer()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/utils/fsdp_utils.py#L233-L278)（[Trainer 调用点](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L3264-L3271)）：前者在 `FULL_STATE_DICT` 下由 rank0 写 `pytorch_model_fsdp.bin`，在 `SHARDED_STATE_DICT` 下用 `dist_cp.save()` 写 `pytorch_model_fsdp_0/`；后者在 FSDP2 下先 `get_optimizer_state_dict()`，再按同样两种格式保存，`SHARDED` 写 `optimizer_0/`。scheduler 仍然是普通的 `scheduler.pt`，RNG 是每个 rank 的 `rng_state_{rank}.pth`。

```python
# src/axolotl/core/trainers/mixins/checkpoints.py:10-22
class CheckpointSaveMixin(Trainer):
    """Mixin to handle saving the optimizer and scheduler if they are not savable."""

    def _save_optimizer_and_scheduler(self, output_dir):
        try:
            super()._save_optimizer_and_scheduler(output_dir)
        except (NotImplementedError, KeyError) as exc:
            # TODO: fix fsdp2 optimizer saving
            LOG.warning_once(
                f"Trainer does not support saving optimizer and scheduler:  {exc}\n"
                "Optimizer and scheduler states were not saved - resuming from checkpoints "
                "for this training run will not be possible.",
            )
```

这个 mixin 的设计目标是在保存 optimizer 失败时避免中断训练。代价很明确：一旦进入 `except`，当前目录虽然仍叫 `checkpoint-*`，却不是完整可恢复 checkpoint；而 `# TODO: fix fsdp2 optimizer saving` 说明这仍是一个被承认的开放问题。更隐蔽的不对称在于 Axolotl 只覆盖了保存侧：源码里没有 Axolotl 自写的 `_load_optimizer_and_scheduler`，optimizer/scheduler 的恢复 100% 走 Transformers 原生逻辑；Axolotl 唯一接管的恢复逻辑是 RNG（`RngLoaderMixin`）。因此，一个 optimizer 被静默跳过的 checkpoint，在 resume 时不会得到来自 Axolotl 的额外提示。

### 5.3 resume：从 `checkpoint-*` 还原模型、optimizer、scheduler 与 RNG

Resume 的入口在 `axolotl/train.py`：先 `determine_last_checkpoint(cfg)` 选目录，再把 `resume_from_checkpoint` 传给 `trainer.train()`。[`determine_last_checkpoint()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/train.py#L11-L47) 只按 `checkpoint-*` 的目录名数字后缀排序，`auto_resume_from_checkpoints` 为真时选最大的 step 写回 `cfg.resume_from_checkpoint`；它不校验 checkpoint 属于哪个模型、哪套并行配置或哪次训练。

```python
# src/axolotl/utils/train.py:22-47（节选）
    last_checkpoint = None
    checkpoints = sorted(
        (
            p
            for p in Path(cfg.output_dir).glob("checkpoint-*")
            if p.name.split("-")[-1].isdigit()
        ),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if checkpoints:
        last_checkpoint = str(checkpoints[-1])
```
```python
# src/axolotl/train.py:659-660
    resume_from_checkpoint = determine_last_checkpoint(cfg)
    execute_training(cfg, trainer, resume_from_checkpoint)
```

真正的恢复在 Transformers Trainer 里。[`_load_from_checkpoint()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L3312-L3355) 先判断目录里是否有 FSDP checkpoint（存在 `pytorch_model_fsdp_*` 目录或 `pytorch_model_fsdp.bin`），如果当前 Trainer 没开 FSDP 会直接报错；FSDP 分支走 `load_fsdp_model()`。optimizer/scheduler 的恢复则要求 `checkpoint_file_exists` 且 `scheduler.pt` 存在，FSDP 分支调用 `load_fsdp_optimizer()`（[`_load_optimizer_and_scheduler()`](https://github.com/huggingface/transformers/blob/a08ace4bbd97e721c98751deec37d87b026acadc/src/transformers/trainer.py#L3592-L3690)）；[`load_fsdp_optimizer()`](https://github.com/huggingface/accelerate/blob/e6ee1337014f6f97c3cf58f806aa28a0109f09a5/src/accelerate/utils/fsdp_utils.py#L281-L335) 在 FSDP2 下先构造当前 optimizer state 的形状，再用 `dist_cp.load()` 从 `optimizer_0/` 读回并用 `set_optimizer_state_dict()` 写回。RNG 由 Axolotl 的 [`RngLoaderMixin`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/mixins/rng_state_loader.py#L24-L68) 处理：多进程读 `rng_state_{process_index}.pth`，单进程读 `rng_state.pth`；缺失时只记一条 info 日志，不保证可复现。

```python
# transformers/trainer.py:3324-3333（v5.14.1，节选）
        is_fsdp_ckpt = os.path.isdir(resume_from_checkpoint) and (
            any(
                FSDP_MODEL_NAME in folder_name
                for folder_name in os.listdir(resume_from_checkpoint)
                if os.path.isdir(os.path.join(resume_from_checkpoint, folder_name))
            )
            or os.path.isfile(os.path.join(resume_from_checkpoint, f"{FSDP_MODEL_NAME}.bin"))
        )
```
```python
# transformers/trainer.py:3608-3629（v5.14.1，节选）
        checkpoint_file_exists = (
            os.path.isfile(os.path.join(checkpoint, OPTIMIZER_NAME))
            or os.path.isfile(os.path.join(checkpoint, OPTIMIZER_NAME_BIN))
            or (
                os.path.isdir(checkpoint)
                and any(
                    OPTIMIZER_NAME_BIN.split(".")[0] in folder_name
                    for folder_name in os.listdir(checkpoint)
                    if os.path.isdir(os.path.join(checkpoint, folder_name))
                )
            )
        )
        if checkpoint_file_exists and os.path.isfile(os.path.join(checkpoint, SCHEDULER_NAME)):
            ...
            if self.is_fsdp_enabled:
                load_fsdp_optimizer(...)
```

把这条链与第 6 节的 offload 运行态以及常见工程故障放到一起对照，可以得到下面的全生命周期矩阵与故障表，它们回答的是"checkpoint 目录存在"与"训练真的能接着跑"之间的差别。

<div align="center">
  <img src="./pics/fsdp2-checkpoint-offload-timeline.svg" alt="FSDP2 下模型权重、Optimizer、Scheduler、RNG、Trainer 状态与 Offload 运行态在训练、保存、导出与恢复阶段的行为矩阵" width="100%">
</div>

| 现象/配置 | 源码里的实际行为 | 后果 |
| --- | --- | --- |
| `save_only_model: true` | Transformers 跳过 optimizer/scheduler/scaler/RNG 保存 | checkpoint 只有权重；resume 后 optimizer 从头开始，调度器步数也会错位 |
| FSDP2 optimizer 保存失败 | `CheckpointSaveMixin` 捕获 `NotImplementedError`/`KeyError`，只 warning | 训练继续，但该 checkpoint 不可完整恢复；warning 容易被日志淹没 |
| 量化 base + LoRA 的 FSDP2 run | 只 gather adapter，optimizer/RNG 保存包在 try/except | 目录名为 `checkpoint-*`，失败时是 adapter-only、不可 resume |
| `auto_resume_from_checkpoints: true` | 只选最新 `checkpoint-*` 的数字后缀 | 换模型或复用 `output_dir` 时可能接错 checkpoint，无身份校验 |
| 最终 `output_dir` 当 resume 目录 | 最终保存不写 optimizer/scheduler/RNG（只写模型与 config） | 应指向 `checkpoint-*` 而不是最终输出目录 |
| `SHARDED_STATE_DICT` 最终保存 | 自动 merge 依赖最近 checkpoint 的 `pytorch_model_fsdp_0/` | 关闭中间保存时缺失可 merge 输入，最终目录缺少 HF 权重 |
| 顶层 `fsdp_final_state_dict_type` | schema 已标 deprecated；主保存路径读的是 `fsdp_config.final_state_dict_type` | 只用顶层字段可能不生效，应写进 `fsdp_config` |
| `merge-sharded-fsdp-weights` CLI | 只合并模型权重到 safetensors，不恢复 optimizer/scheduler | 不能把它当成"恢复训练状态"的工具 |
| CP + 保存 | `AxolotlTrainer._save()` 在 `context_parallel_size > 1` 时把 state dict 张量 `detach().cpu()` | 修复 CP eval 后 safetensors storage 指针问题，但保存时 CPU 内存峰值上升 |
| DistMuon + resume | optimizer state 保存仍走上游路径，Axolotl 未补齐 | Muon 的 `momentum` 与 AdamW 组的 `group["step"]` 状态可能丢；长训前应先验证 resume 后的 loss 连续性 |

## 六、其它显存开关的边界：offloading 与 MoE expert quantization

把 GC、activation offloading、layer offloading 与 MoE expert quantization 放到同一张表里，才能看清"省显存"到底省的是哪一类对象，以及它们和 checkpoint 的交界处。这些开关的配置分流在 [`_configure_gradient_checkpointing()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/builders/base.py#L581-L610) 与 [`check_gradient_checkpointing_w_offload()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1425-L1448)；MoE 量化的开关校验在 [`check_quantize_moe_experts()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/config.py#L1874-L1897)，执行则在 [`patch_moe_quantization_on_load()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/moe_quant.py#L71-L143)。

| 机制 | 省的是什么 | 接入方式 | 硬约束/已知缺口 |
| --- | --- | --- | --- |
| `gradient_checkpointing` | 激活（用重算换） | 写入 `TrainingArguments`，由 Transformers 在层 `__call__` 中重算 | `use_reentrant` 默认值受 normalize 与后端影响；FSDP full shard 下建议用 FSDP activation checkpointing |
| `activation_offloading: true` | autograd saved tensors（搬到 CPU pinned memory） | TRL `OffloadActivations` + CUDA stream（含 Axolotl live-stream 与 compute-stream clone patch）；训练 step 外层进入 context；full finetune 时模型加载阶段还会调 `ac_wrap_hf_model()` 包 `GradientCheckpointingLayer`，LoRA/QLoRA 路径不 wrap | 需要 GC；输出头被显式排除；依赖 CPU pinned memory 与 stream 同步；LoRA 与 full finetune 的包装策略不同 |
| `activation_offloading: hidden_states` | checkpointed layer 输入的 `hidden_states`（含 DTensor shard，搬到 CPU） | `use_reentrant=True` 时在模型加载期用 `HiddenStatesOffloadCheckpoint` 替换 `torch.utils.checkpoint.CheckpointFunction`；Trainer 侧 `ActivationOffloadingMixin` 进入 `CheckpointHiddenStatesOffload`（基于 `saved_tensors_hooks` 与 `GradientCheckpointingLayer.__call__` 标记，覆盖非重入路径） | 需要 GC；加载期的 `patch_hidden_states_offload()` 仅在 `use_reentrant=True` 时生效，否则直接返回 |
| `activation_offloading: legacy` | checkpointed layer 边界的 hidden states（CPU） | 全局替换 `transformers.modeling_utils.checkpoint` | 进程级 patch，生产路径不恢复；依赖上游函数名 |
| `activation_offloading: disk` | 文档声称写磁盘 | validation 会把 `gradient_checkpointing: offload_disk` 改成 `"disk"`；但 PatchManager 检查的是 `"offload_disk"` | 源码条件不一致，`"disk"` 目前不会触发 disk wrapper；不要把它当成可用路径 |
| `layer_offloading` | frozen decoder layer 参数 | Trainer 初始化时创建 `LayerOffloadManager`，用 forward/backward hooks 搬运 `param.data` | 只处理 `requires_grad=False` 参数；依赖类名含 `DecoderLayer`/`TransformerBlock`；训练结束未自动移除 hooks |
| `quantize_moe_experts` | 3D expert base weights（加载期量化并释放 bf16） | 替换 `transformers.core_model_loading.set_param_for_module`，按需替换成 4bit/8bit parametrization | 需要 `adapter` 为 lora/qlora 且有 `load_in_4bit`/`load_in_8bit`；只处理 CUDA、`ndim>=3`、名字含 `expert` 的参数；不改变 MoE dispatch |
| `fsdp_config.activation_checkpointing` | FSDP wrapper 内的激活重算 | 在 FSDP2 prepare 阶段应用 activation checkpointing | 与 HF `TrainingArguments.gradient_checkpointing` 不是同一个开关；不要与 activation offloading 混用 |

这里最值得单独提醒的是三个"看起来开了、其实没走预期路径"的边界。第一，`activation_offloading: disk` 与 PatchManager 的 `"offload_disk"` 条件不匹配，按当前源码它不会触发磁盘 offload，见 [`_apply_gradient_checkpointing_patches()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/patch_manager.py#L752-L773) 与 validation 的 [`"offload_disk" → "disk"` 改写](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1436-L1442)。第二，`quantize_moe_experts` 的过滤条件要求 `param_value.is_cuda`；而 `cpu_ram_efficient_loading` 在 FSDP2 下会把非 rank0 的 `device_map` 设成 `"meta"`，这时加载期量化 patch 可能命中不到这些 expert 参数（[过滤条件](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/moe_quant.py#L105-L142)）。第三，MoE expert quantization 只是把 3D `nn.Parameter` 换成量化 parametrization，并没有实现 expert parallel 的 dispatch/combine；它的显存收益集中在 expert base weights 与加载峰值，不覆盖激活、logits 或 expert 路由通信。PEFT 侧还专门 patch 了 `target_parameters` 的匹配与 wrapper 顺序（[`patch_peft_target_parameters_matching()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/moe_quant.py#L151-L317)），因为量化后的 synthetic parametrization 路径会让常规 suffix 匹配找不到目标；这部分是"能挂上 LoRA"与"merge 后 shape 对得上"的关键，不是普通的性能细节。

还有一个容易忽略的差异来自 `activation_offloading` 的包装策略：当前基线里，`ao` 为真且模型**不是 adapter**（full finetune）时才会在模型加载阶段调用 `ac_wrap_hf_model()`；LoRA/QLoRA 路径注释写得很清楚，offloader 本身是 adapter-aware 的，纯 offload 比"重算 + offload"更省，因此不再额外 wrap。`activation_offloading: hidden_states` 则是独立分支：在 [`_apply_activation_checkpointing()`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/loaders/model.py#L352-L378) 中只有在 `gradient_checkpointing_kwargs["use_reentrant"]` 为真时才调 `patch_hidden_states_offload()` 替换 `CheckpointFunction`，否则直接返回并由 Trainer 侧 `ActivationOffloadingMixin` 的 `CheckpointHiddenStatesOffload` 承接。因此判断 `activation_offloading` 的实际路径时，`true` 需结合 `adapter`（full finetune 才 wrap），`hidden_states` 则需结合 `use_reentrant`。

---

## 七、来源与核验边界

本文源码结论均对照 Axolotl [`c8440999d34f0b4a2c4f4383f4fd84067c9aba44`](https://github.com/axolotl-ai-cloud/axolotl/tree/c8440999d34f0b4a2c4f4383f4fd84067c9aba44) 与下列固定版本的第三方依赖逐段确认。

第三方依赖的锚点如下：CCE 使用 Axolotl fork 的 [`5f0c7a7778b5b17d37738fae10065ed3034373af`](https://github.com/axolotl-ai-cloud/ml-cross-entropy/tree/5f0c7a7778b5b17d37738fae10065ed3034373af)（基线安装脚本写死 `5f0c7a7`）；Liger 使用 [`pyproject.toml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/pyproject.toml#L82-L85) pin 的 `liger-kernel==0.8.0`；Transformers 使用 `v5.14.1` 标签对应的 [`a08ace4bbd97e721c98751deec37d87b026acadc`](https://github.com/huggingface/transformers/tree/a08ace4bbd97e721c98751deec37d87b026acadc)；Accelerate 使用 `v1.13.0` 的 [`e6ee1337014f6f97c3cf58f806aa28a0109f09a5`](https://github.com/huggingface/accelerate/tree/e6ee1337014f6f97c3cf58f806aa28a0109f09a5)；Distributed Muon 来自 `axolotl-contribs-mit==0.0.6` 的 sdist。基线 [`pyproject.toml`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/pyproject.toml#L13-L23) 写的是 `torch>=2.11.0`、`transformers==5.14.1`、`accelerate==1.13.0`、`liger-kernel==0.8.0`；涉及 Transformers 的 checkpoint 与 TP 行为按 `v5.14.1` 源码核对，涉及 Accelerate 的 FSDP2 行为按 `v1.13.0` 源码核对，Liger wheel 内部 kernel 未展开，只按 Axolotl 侧的调用与分发描述。

需要注意两处容易混淆的版本与字段口径。第一，CCE fork 在当前基线的插件入口、安装脚本与插件 README 中均固定为 `5f0c7a7`；若本地仍安装早期 revision `fec1a88`，`transformers/llama.py` 因保留 `cache_position` 参数会导致行号与本文所引 `5f0c7a7` 偏移约 1 行，`cce.py`、`cce_backward.py`、`vocab_parallel/utils.py` 与 `linear_cross_entropy.py` 的核心逻辑一致。第二，`activation_offloading` 在当前基线包含 `true`、`legacy`、`hidden_states`、`disk` 四种取值，其中 `disk` 与 PatchManager 检查的 `"offload_disk"` 条件仍不匹配。

本文没有在 GPU 上运行 CCE、Liger FLCE、Muon 或 FSDP2 resume，也没有测量显存峰值、吞吐或 loss parity。第一节的显存账（logits 2.32 GiB、141.50 GiB、hidden states 与 `dE` 3.81 GiB、`lse` 32 KiB 等）全部是按 Qwen3-8B 的 `vocab_size=151936`、`hidden_size=4096`、bf16/fp32 字节数推导的形状口径；CCE 的 forward 三次 all-reduce（合计约 96 KiB）与 backward 的 64 MiB 也是按 `N=8192`、`H=4096`、TP=2 的理论 payload，不含 NCCL 协议开销与临时 buffer。Muon 的 21.5 MiB shard、172 MiB 完整矩阵同样是按 `[11008, 4096]` 与 fp32 状态算出来的。DistMuon 的外部源码来自 `0.0.6` sdist，本文对它的全部判断都停留在该版本；如果 `axolotl-contribs-mit` 升级，`dp_shard` 抽取、`all_to_all` 与状态初始化都可能变化，需要重新核对。

测试覆盖方面，当前仓库有 CCE 的 e2e 与配置测试、Liger 的 e2e 与字段测试、Muon + FSDP2 的多卡 e2e、activation offloading 的 smoke 测试，以及针对 FSDP2 量化 base LoRA 的无 GPU stub 单测（[`tests/core/test_quantized_lora_checkpoint_resume.py`](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/tests/core/test_quantized_lora_checkpoint_resume.py#L1-L45)）；但没有看到"FSDP2 sharded checkpoint 保存后 resume 并验证 optimizer/scheduler 连续性"的真实 e2e 覆盖，也没有看到"FSDP2 + Liger FLCE + 可训练 lm_head"的端到端验证。对于要上生产的读者，最值得先补的三个 smoke test 是：一是保存一个 `SHARDED_STATE_DICT` checkpoint 后 resume，对比 optimizer step 与 loss 曲线；二是打开 CCE 或 Liger 后检查 `outputs.logits` 是否为 `None`，确认下游 callback/metric 不依赖 logits；三是在 FSDP2 + 对应 loss 配置下打印 `lm_head.weight` 的实际类型（普通 Tensor、DTensor 或参数包装），确认 patch 分支命中。

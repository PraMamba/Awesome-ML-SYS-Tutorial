# DCP 分片与 HuggingFace SafeTensors 之间：NeMo AutoModel 分布式 checkpoint 的三层表示

把 FSDP2 训完的模型交给推理同事时，对方通常只想要一句 `AutoModelForCausalLM.from_pretrained(path)`；而训练脚本留下的 `model/` 目录里，一开始摆着的是 `shard-00001-model-00001-of-00001.safetensors` 这样一排文件，直接传入该目录会因缺少 `model.safetensors.index.json` 而失败。我最初以为既然 DCP 的 `save` 已经导出了 `.safetensors`，HuggingFace 就该能直接读；真正读完 AutoModel 的 checkpoint 目录后才明白，DCP 负责的是"每个 rank 把自己的 shard 连同它在全局张量中的偏移写下去"，而 HF 能读的权重是另一步合并（consolidation）的产物，两者之间还隔着全局形状推断、分片拼接、索引生成和一组 rank 间协调。

如果对 FSDP2 的 DTensor 分片和 `get_model_state_dict` 还不熟，可以先看 [FSDP2 系统学习教程](../fsdp2/readme.md)；五个训练框架在 checkpoint 维度上的横向分类见 [同一个设计问题，五种工程答案](../../rlhf/training-backend-landscape/readme.md)。本篇不再做横向比较，只沿 NeMo AutoModel 自己的调用链，回答下面四个问题：

1. 训练时的分片状态字典、可恢复的 DCP shard、HF 可读的 consolidated 文件，各自是什么表示，必须携带哪些元数据；
2. `save_model` 如何把 DTensor shard 交给 DCP，自定义存储写入器又如何把 chunk 偏移塞进 SafeTensors header；
3. consolidation 怎样从一堆 shard 推断全局形状并拼出 `model-*.safetensors` 与索引，工作由哪些 rank 承担；
4. 加载与重分片、PEFT、async 保存和离线导出分别在哪一层生效，哪些边界没有自动保护。

后文涉及的核心源码位置如下：

| 节点 | 源码位置 | 本文关注点 |
| --- | --- | --- |
| 配置与合并模式 | [config.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/config.py#L60-L135) | `SaveConsolidatedMode`、`save_consolidated` 三态、async 版本守卫 |
| Checkpointer 初始化 | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L547-L611) | 两个 async context、Gloo 组、addon 注册 |
| `save_model` | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L614-L752) | 三条合并路线、state dict 适配、writer 构造 |
| `_do_save` / `_do_load` | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1615-L1704) | PEFT 旁路、planner、`dcp.save/load` 与 `async_save` |
| async 等待与延迟合并 | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1389-L1484) | `async_wait`、staging 等待、后台 consolidation 线程 |
| writer / reader 选择 | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1935-L2020) | `_HuggingFaceStorageWriter`、上游与 in-tree reader 的分工 |
| consolidated 索引 | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1785-L1903) | 沿用原始 HF index、移除不持久化键、补齐新键 |
| 离线合并脚本 | [checkpointing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1706-L1767) | `consolidate.sh` 的默认参数与 `CAST_DTYPE` |
| ModelState / OptimizerState | [stateful_wrappers.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/stateful_wrappers.py#L401-L681) | DTensor 分片、PEFT 收集、PP 聚合、flattened optimizer state |
| HF writer | [hf_storage.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/hf_storage.py#L94-L235) | `save_sharded`、每 rank 一个 shard 文件、`finish()` 合并入口 |
| HF reader | [hf_storage.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/hf_storage.py#L394-L466) | 从 `saved_offsets` 还原 `TensorStorageMetadata` |
| SafeTensors header 写入 | [filesystem.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/filesystem.py#L437-L535) | chunk shape、`DCP_SHARDING_INFO`、流式写张量 |
| 文件命名与 metadata 键 | [hf_utils.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/hf_utils.py#L25-L88) | `SHARDED_FILE_NAME`、`DCP_SHARDING_INFO`、`saved_offsets` |
| consolidation 解析与写入 | [consolidate_hf_safetensors.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L270-L471) | 全局形状推断、mmap 读 shard、子张量拼接 |
| 分布式 consolidation | [consolidate_hf_safetensors.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L992-L1131) | 输出 shard 分配到 rank、错误同步、rank 0 写索引 |
| HF / PEFT addon | [addons.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/addons.py#L145-L298) | `.hf_metadata`、`adapter_config.json`、`automodel_peft_config.json` |
| recipe 调用点 | [base_recipe.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/recipes/base_recipe.py#L256-L393) / [train_ft.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/recipes/llm/train_ft.py#L606-L614) | `async_wait` 前置、`is_final_checkpoint`、checkpointer 构建 |
| mesh 上下文 | [mesh_utils.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/distributed/mesh_utils.py#L322-L340) | `(pp, dp_replicate, dp_shard, cp, tp)` 5D mesh |
| 端到端断言 | [test_hf_consolidated_llm.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/functional_tests/checkpoint/test_hf_consolidated_llm.py#L993-L1021) | 两 rank 目录结构与文件列表 |
| async 延迟合并测试 | [test_async_deferred_consolidation.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tests/unit_tests/checkpoint/test_async_deferred_consolidation.py#L91-L127) | 线程等 `upload_completion`、writer 不重复合并 |

## 三种"模型权重"表示

讨论 checkpoint 之前，先把"同一个模型"在系统里可能存在的三种形态分开。**第一种是训练进程内的分片状态字典**：在 FSDP2 或 TP 下，参数以 DTensor 形式存在，`get_model_state_dict` 默认返回的也是带 placement 的 DTensor，而不是把整个张量收集到某张卡上；每个 rank 只拥有一部分 chunk。**第二种是可恢复的 DCP shard**：每个 rank 把自己的 chunk 写进文件，并在元数据里记录该 chunk 在全局张量中的 `saved_offsets` 与全局 dtype；任何一个 rank 都不需要事先看到完整张量。**第三种是 HF 可读的 consolidated 文件**：每个张量都是完整形状，按 `fqn_to_index_mapping` 分散进若干 `model-0000X-of-0000Y.safetensors`，另有 `model.safetensors.index.json` 把 FQN 映射到文件，再配上 `config.json` 与 tokenizer。

三种表示之间真正需要传递的信息只有三样：全局形状、每个 chunk 的偏移、以及 chunk 所属的 FQN 与 dtype。区别在于由谁、在什么时候把这些信息补齐。最朴素的 HF 导出是在训练结束后把所有 rank 的完整张量 all-gather 到 rank 0，由 rank 0 一次性 `save_file`；这样代码最少，但同步点、rank 0 内存和通信量都随模型规模线性上涨，而且训练中途没法低成本地反复保存。AutoModel 选择的是让 DCP 在保存阶段只写各 rank 已有的 chunk（不收集完整张量），把全局形状和偏移写进每个 shard 的 SafeTensors header；等到需要 HF 可读格式时，再由 consolidation 读取所有 shard 的 header，按偏移把 chunk 搬进完整张量的缓冲区。

下图把这三层表示、PEFT 旁路以及四条导出/合并出口放在同一张架构图里，注意 `.hf_metadata/` 由 `ConsolidatedHFAddon.pre_save` 在 DCP 写入前于 group rank 0 预写，而不是由 `_HuggingFaceStorageWriter` 生成：

<div align="center">
  <img src="./pics/three-layer-architecture.svg" alt="NeMo AutoModel 分布式 checkpoint 三层表示、PEFT 旁路与四条导出路径架构图" width="100%">
</div>

四条导出出口的代码分别落在 `checkpointing.py` 的 `save_model`、`_schedule_deferred_consolidation`、writer 的 `finish()` 和 `_maybe_write_offline_consolidation_script` 中，后文按调用顺序逐一拆开。

## 一个两卡 FSDP2 例子：字节数落在哪

在进入调用链之前，先拿一个能算清楚的小模型当坐标系。假设模型只有两个会被保存的权重：`model.embed_tokens.weight` 形状 `[16000, 512]`、BF16，以及 `model.layers.0.self_attn.q_proj.weight` 形状 `[512, 512]`、BF16；`lm_head.weight` 与 embedding 共享（tied），因此保存时会被剔除。按 FSDP2 的 `dp_shard=2` 切分，embedding 沿第 1 维切成两个 `[16000, 256]`，`q_proj` 沿第 0 维切成两个 `[256, 512]`。于是：

- embedding 完整张量占 `16000 × 512 × 2 = 16,384,000` 字节，正好 `15.625 MiB`；单个 shard 占 `8,192,000` 字节，即 `7.8125 MiB`；
- `q_proj` 完整张量占 `512 × 512 × 2 = 524,288` 字节，即 `0.5 MiB`；单个 shard 占 `0.25 MiB`；
- 整个模型的有效 payload 是 `15.625 + 0.5 = 16.125 MiB`，在不考虑复制参数时，两个 rank 的 shard 文件 payload 之和应近似等于这个数；
- 如果用 `save_consolidated` 导出，consolidated 目录的完整张量 payload 同样是 `16.125 MiB`，只是它们被重新拆进 `model-*.safetensors`；额外的 `model.safetensors.index.json` 只记录 FQN 到文件名的映射与总字节数，不复制权重。

这些数字是源码推导，口径是 `shape_numel × dtype_size`；真实磁盘占用还要加每个 safetensors 文件的 JSON header（大小取决于 FQN 数和偏移位数），以及 optimizer、dataloader、RNG 等状态。功能测试 `test_hf_consolidated_llm.py` 对两 rank 的 LLM 场景断言了下面这组路径同时存在：

```python
# tests/functional_tests/checkpoint/test_hf_consolidated_llm.py:994-1012（节选，去掉重复断言项）
output_files = [
    "model",
    "optim",
    "step_scheduler.pt",
    "dataloader/dataloader_dp_rank_0.pt",
    *[f"rng/rng_global_rank_{global_rank}.pt" for global_rank in range(torch.distributed.get_world_size())],
    "model/shard-00001-model-00001-of-00001.safetensors",
    "model/shard-00002-model-00001-of-00001.safetensors",
    "model/consolidated/model-00001-of-00001.safetensors",
    "model/consolidated/config.json",
    "model/consolidated/model.safetensors.index.json",
    "model/consolidated/tokenizer_config.json",
    "model/consolidated/tokenizer.json",
    "model/consolidated/generation_config.json",
    "optim/__0_0.distcp",
    "optim/__1_0.distcp",
    "optim/.metadata",
    "step_scheduler.pt",
    "config.yaml",
    "losses.json",
]
```

这段断言有三个值得记下来的事实，它们直接对应后面的代码：模型 shard 的文件名是 `shard-0000N-model-00001-of-00001.safetensors`，即使 consolidated 有多个文件，模型 shard 仍然是"每个 rank 一个文件"；model 目录下**没有** DCP 的 `.metadata`，而 optim 目录下有 `__0_0.distcp`、`__1_0.distcp` 和 `.metadata`；consolidated 目录同时收到权重和 config/tokenizer 等元数据。后两条不是偶然：模型路径使用自定义 HF writer，它重写了 `finish`，不写 DCP 的 `.metadata`，恢复时依靠 safetensors header 重建；optimizer 走默认 DCP FileSystemWriter，所以保留 `.distcp + .metadata`。

## 保存主链：从 DTensor shard 到带 saved_offsets 的 SafeTensors

### 配置先决定走哪条出口

checkpoint 的配置与合并时机枚举集中在 [config.py:60-135](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/config.py#L60-L135)，其中 `SaveConsolidatedMode` 将导出时机定义为三态枚举：

```python
# nemo_automodel/components/checkpoint/config.py:60-65
class SaveConsolidatedMode(str, Enum):
    """Controls when consolidated HF safetensors are exported."""

    FALSE = "false"
    FINAL = "final"
    EVERY = "every"
```

与保存和合并直接相关的配置字段位于 `config.py:99-135`：`save_consolidated` 默认为 `"final"`，`model_save_format` 默认为 `"safetensors"`，`is_async` 默认为 `False`，`cpu_offload` 决定 DCP 是否把 state dict 张量先搬到 CPU，`single_rank_consolidation` 决定合并是否只由 rank 0 完成，`staging_dir` 决定 consolidation 的临时文件写到哪里。三个模式分别对应不同导出时机：`every` 在每个 checkpoint 都导出 HF 权重，`final` 只在训练结束时导出，`false` 则只留 shard 和离线脚本；为兼容旧布尔配置，`_normalize_save_consolidated` 会把布尔 `True` 规范化为 `EVERY`、把 `False` 规范化为 `FALSE`。

异步开关同样有版本保护：

```python
# nemo_automodel/components/checkpoint/config.py:210-213
# Async is only enabled for torch >= 2.9.0 currently because of large API changes in async DCP from 2.8.0 to 2.9.0
if self.is_async and not _is_geq_torch_2_9():
    logging.error("Async mode is only supported for torch >= 2.9.0, disabling async mode")
    self.is_async = False
```

`__post_init__` 的版本保护会在 PyTorch 低于 2.9 时记录错误日志并强制将 `is_async` 设为 `False`，不抛异常。

`CheckpointingConfig.build` 再把这些参数连同 rank 和进程组装进 `Checkpointer`。训练 recipe 在 `train_ft.py` 里构造它的方式如下：

```python
# nemo_automodel/recipes/llm/train_ft.py:606-614
# Build the checkpointer from its config
self.checkpointer = checkpoint_config.build(
    dp_rank=self._get_dp_rank(include_cp=True),
    tp_rank=self._get_tp_rank(),
    pp_rank=self._get_pp_rank(),
    moe_mesh=self.moe_mesh,
    process_group=getattr(self.mesh_context, "process_group", None),
    pp_group=self._get_pp_group(),
)
```

注意这里传给 `Checkpointer` 的 `dp_rank`、`tp_rank`、`pp_rank` 不参与模型权重的切分计算：它们只在保存 dataloader 的 `*_dp_rank_*.pt` 和 RNG 的 `*_global_rank_*.pt` 时用来选文件名，以及让 PEFT 路径判断谁是本组 rank 0。模型和 optimizer 的切分信息来自 `ModelState` 里的 DTensor 与 `process_group`，不是从这三个整数重新推出来的；`moe_mesh` 则被传给 MoE 的 state dict adapter，并用于判断是否存在专家并行。这一点在"Reshard 不是 Checkpointer 自己算的"一节还会展开。

### save_model：一次保存的五个阶段

`save_model` 是模型保存的总入口（[checkpointing.py:614-752](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L614-L752)）。它先把合并策略翻译成两个布尔量 `consolidate_on_all_ranks` 与 `defer_consolidation`，再决定后续由谁执行 consolidation：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:638-659
model_dir = os.path.join(weights_path, "model")
should_write_consolidated = _should_write_consolidated_safetensors(self.config, is_final_checkpoint)
consolidated_dir = os.path.join(model_dir, "consolidated") if should_write_consolidated else None
hf_metadata_dir = os.path.join(model_dir, ".hf_metadata") if _should_write_hf_metadata(self.config) else None
_ensure_shared_dirs(model_dir, consolidated_dir, hf_metadata_dir, process_group=self.process_group)

# Because this call lies outside of the dcp save call, we need to consolidate on all ranks on the main process
# of all ranks, which lies on the critical path. Therefore, we can only do this outside of async mode.
# In async mode the same distributed consolidation is deferred to a background thread on every rank that
# waits for the async upload to finish, instead of the storage writer's single-rank finish() consolidation.
# If single_rank_consolidation is set, we skip distributed consolidation and let rank 0 handle it
# via the storage writer's finish() method - useful for Unity Catalog Volumes.
consolidate_on_all_ranks = (
    should_write_consolidated and not self.config.is_async and not self.config.single_rank_consolidation
)
defer_consolidation = (
    should_write_consolidated and self.config.is_async and not self.config.single_rank_consolidation
)
consolidation_process_group = (
    self._consolidation_process_group if self._consolidation_process_group is not None else self.process_group
)
```

这段把三条合并路线直接写在注释里：同步且允许分布式合并时走 `consolidate_on_all_ranks`；异步时走 `defer_consolidation`，把合并交给后台线程；`single_rank_consolidation=True` 时两条都为假，交给 storage writer 自己的 `finish()`。`_ensure_shared_dirs` 会建目录并做 barrier，避免某个 rank 先写文件时目录还没出现。

接下来是条件分支最多的部分：取分片状态字典、适配成 HF 命名、剔除不应落盘的键、计算索引映射，然后调用 `_do_save` 并在前后跑 addon：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:661-684
model_state = ModelState(
    model,
    self.config.is_peft,
    cpu_offload=self.config.cpu_offload,
    pp_group=self.pp_group,
)
state_dict = model_state.state_dict()

# Convert to HF format if using custom model implementations.
state_dict = _maybe_adapt_state_dict_to_hf(
    model_state.model[0],
    state_dict,
    quantization=False,
    device_mesh=self.moe_mesh,
    v4_compatible=self.config.v4_compatible,
    legacy_paramwrapper_layout=self.config.legacy_paramwrapper_layout,
)
if self.config.model_save_format == SerializationFormat.SAFETENSORS:
    # Module metadata (e.g. Transformer Engine state) is not part of HF weights.
    state_dict = {key: value for key, value in state_dict.items() if not key.endswith("_extra_state")}
# MoE adapters return non-contiguous views; safetensors.save rejects those.
_materialize_to_hf_views_for_save(state_dict)
# Build the consolidated model.safetensors.index.json if needed
fqn_to_file_index_mapping = self._maybe_build_consolidated_index(model_state, state_dict)
```

第一个关键点是 `ModelState.state_dict()` 的返回值形态。对普通模型，它调用 `get_model_state_dict` 且不传 `full_state_dict=True`，所以 FSDP2 下拿到的是 DTensor 分片；只有 PEFT 才会显式要 `full_state_dict=True` 或走本地收集。第二个关键点是 `_maybe_adapt_state_dict_to_hf`：自定义模型（例如 MoE 模型）可能用 native 的权重布局，这里通过 `state_dict_adapter.to_hf` 转成 HF FQN；如果模型没有 adapter，则原样返回。第三点是 safetensors 写不了 `_extra_state` 与非连续 view，所以这里先剔除 TE 的模块元数据，再用 `_materialize_to_hf_views_for_save` 把非连续张量逐个 materialize 成连续副本。最后 `_maybe_build_consolidated_index` 只计算"哪个 FQN 应该进 consolidation 的哪个输出文件"，此时还没有做任何合并。

真正的 DCP 调用与合并安排集中在 `save_model` 尾部：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:711-751
storage_writer = self._get_storage_writer(
    consolidated_dir,
    fqn_to_file_index_mapping,
    fqn_to_dtype_mapping,
    model_dir,
    consolidate_on_all_ranks or defer_consolidation,
)
self._model_ctx.future = self._do_save(state_dict, model_dir, storage_writer)

for addon in self._addons:
    addon.post_save(
        consolidated_path=consolidated_dir,
        hf_metadata_path=hf_metadata_dir,
        process_group=consolidation_process_group,
    )

if consolidate_on_all_ranks:
    consolidate_safetensors_files_on_every_rank(
        input_dir=model_dir,
        output_dir=consolidated_dir,
        fqn_to_index_mapping=fqn_to_file_index_mapping,
        num_threads=5,
        use_staging=self.config.staging_dir is not None,
        staging_dir=self.config.staging_dir,
        fqn_to_dtype_mapping=fqn_to_dtype_mapping,
        process_group=consolidation_process_group,
    )
    if self.config.diffusers_compatible:
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            _maybe_rename_index_for_diffusers(consolidated_dir)
    if is_rank_0():
        logger.info("Successfully exported consolidated HF safetensors to %s.", consolidated_dir)
elif defer_consolidation:
    self._schedule_deferred_consolidation(
        self._model_ctx.future,
        model_dir,
        consolidated_dir,
        fqn_to_file_index_mapping,
        fqn_to_dtype_mapping,
        consolidation_process_group,
    )
```

这段调用有四个关键点。其一，`_get_storage_writer` 的最后一个参数是 `consolidation_handled_externally`：当同步全 rank 合并或异步延迟合并会接管时，writer 收到的 `consolidated_output_path` 是 `None`，它自己的 `finish()` 就不会再合并一次；只有 `single_rank_consolidation=True` 时 writer 才带上输出路径。其二，`post_save` 在 `_do_save` 之后立即执行，负责把 `.hf_metadata` 里的 config/tokenizer 复制到 `consolidated/`；它不依赖权重已经写完，所以同步和异步都能在此时执行。其三，同步全 rank 合并是**阻塞在当前调用栈**里的：`dcp.save` 返回之后还要等所有被分配到的输出文件写完，训练 step 才继续。其四，异步路径把 future 传给 `_schedule_deferred_consolidation`，后台线程会先等 `future.upload_completion`，再跑同一套分布式合并。

### _do_save：DCP 集成与 PEFT 旁路

`_do_save` 同时服务 model 和 optimizer 两条路径（[checkpointing.py:1646-1704](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1646-L1704)），因此先按 path 判断是不是 model，再对 PEFT 做一次特殊处理：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1663-1704（节选）
is_model = _is_model_checkpoint_path(path)
# PEFT saving is done on rank0 so it is a special case
if self.config.is_peft and is_model:
    if not torch.distributed.is_initialized() or torch.distributed.get_rank(group=self.process_group) == 0:
        _save_safetensors(state_dict, _adapter_path(path))
    if torch.distributed.is_initialized():
        torch.distributed.barrier(group=self.process_group)
    return

ret = None
planner_cls = _ModelSavePlanner if is_model else _OptimizerSavePlanner
planner = planner_cls(self._planner_cache_namespace)

# Routes to MSC storage write for cloud paths
storage_writer = _maybe_msc_writer(path, storage_writer)

if self.config.is_async:
    ctx = self._model_ctx if is_model else self._optim_ctx
    if ctx.stager is None:
        ctx.stager = DefaultStager()
    ret = dcp.async_save(
        state_dict,
        checkpoint_id=path,
        storage_writer=storage_writer,
        process_group=ctx.process_group,
        async_stager=ctx.stager,
        async_checkpointer_type=AsyncCheckpointerType.PROCESS,
        planner=planner,
    )
    ctx.staging_active = True
else:
    process_group = getattr(self, "process_group", None)
    process_group_kwargs = {"process_group": process_group} if process_group is not None else {}
    dcp.save(
        state_dict,
        checkpoint_id=path,
        storage_writer=storage_writer,
        planner=planner,
        **process_group_kwargs,
    )
return ret
```

先看 PEFT 分支：模型权重根本不进 DCP，而是由本进程组内的 rank 0 直接 `_save_safetensors` 写 `adapter_model.safetensors`，其余 rank 在 barrier 等它。`_save_safetensors` 同时支持本地路径与 `msc://` 云路径，云路径时用 `safetensors.torch.save` 序列化到内存再流式写。PEFT 绕过 DCP 的前提是 adapter 体积小、各 rank 内容一致，且 HF PEFT 生态直接读取单文件 `adapter_model.safetensors`；在 `ModelState` 里 PEFT 也会把可训练参数收集成完整张量，而不是分片。

再看非 PEFT 分支：model 和 optimizer 分别用 `_ModelSavePlanner`、`_OptimizerSavePlanner`，二者都继承 `dcp.DefaultSavePlanner` 并打开 `enable_plan_caching=True`，并通过 checkpointer 级随机 `cache_namespace` 将两类 plan 缓存隔离，避免同一个 checkpointer 反复保存时模型与优化器的 plan 缓存互相污染。

同步路径调 `dcp.save`，传入自定义 `storage_writer` 和 `process_group`；异步路径调 `dcp.async_save`，用独立的 `DefaultStager`、一个专门创建的 Gloo 进程组和 `AsyncCheckpointerType.PROCESS`。`is_async=True` 时，`Checkpointer.__init__`（[checkpointing.py:585-589](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L585-L589)）会预先为 `_model_ctx` 与 `_optim_ctx` 创建 `DefaultStager()` 实例，同时用 `_new_gloo_process_group` 复制当前 `process_group` 的成员创建专用 Gloo 组，避免 NCCL 在异步子进程里被 fork 或多线程使用；每次 `async_wait()` 等待上传完成后会调用 `_release_async_stager` 关闭并置 `ctx.stager = None`，`_do_save` 中的 `if ctx.stager is None:`（`checkpointing.py:1682-1683`）用于后续保存时重建新的 `DefaultStager`。

### 自定义 HF writer：把 chunk 偏移写进 SafeTensors header

`_get_storage_writer` 在 safetensors 模式下返回 `_HuggingFaceStorageWriter`（[checkpointing.py:1958-1967](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1958-L1967)），它是 `FsspecWriter`（继承自 PyTorch `FileSystemWriter`）的子类：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1958-1967
if self.config.model_save_format == SerializationFormat.SAFETENSORS:
    return _HuggingFaceStorageWriter(
        path=model_path,
        save_sharded=True,
        consolidated_output_path=consolidated_output_path if not consolidation_handled_externally else None,
        fqn_to_index_mapping=fqn_to_index_mapping,
        fqn_to_dtype_mapping=fqn_to_dtype_mapping,
        staging_dir=self.config.staging_dir,
        diffusers_compatible=self.config.diffusers_compatible,
    )
```

`save_sharded=True` 决定了 writer 的文件名和 `finish` 行为，`fqn_to_index_mapping` 在这里只用于 consolidation 与落盘元数据，不会被 `prepare_global_plan` 塞进 DCP 的 `storage_data`（见 [hf_storage.py:164-205](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/hf_storage.py#L164-L205)）：

```python
# nemo_automodel/components/checkpoint/_backports/hf_storage.py:164-205（节选）
def prepare_global_plan(self, plans: list[SavePlan]) -> list[SavePlan]:
    new_plans = []
    for i, plan in enumerate(plans, start=1):
        storage_data: dict[str, Any] = {}
        # save default shard mapping. We only use fqn_to_index_mapping for consolidation.
        # if self._fqn_to_index_mapping is not None:
        #     storage_data["fqn_to_index_mapping"] = self._fqn_to_index_mapping
        if self._save_sharded:
            storage_data["shard_index"] = i
        new_plans.append(dataclasses.replace(plan, storage_data=storage_data))
    return new_plans

def write_data(self, plan: SavePlan, planner: SavePlanner) -> Future[list[WriteResult]]:
    if len(plan.items) == 0:
        fut: Future = Future()
        fut.set_result([])
        return fut

    # storage_plan is a map from key to file index
    storage_data: dict[str, Any] = plan.storage_data
    storage_plan: dict[str, int] | None = None
    shard_index: int | None = None
    if "fqn_to_index_mapping" in storage_data:
        storage_plan = storage_data["fqn_to_index_mapping"]
    if "shard_index" in storage_data:
        shard_index = storage_data["shard_index"]

    buckets = self._split_by_storage_plan(storage_plan, plan.items)
    highest_index = max(storage_plan.values()) if storage_plan is not None else 1
    ...
```

`prepare_global_plan` 里给 `fqn_to_index_mapping` 的那两行被注释掉了，因此 `storage_plan` 在保存阶段为 `None`：每个 rank 的 `plan.items` 全部分到 bucket 1，文件名由 `_gen_file_name(1, 1, shard_index)` 生成。`_gen_file_name` 在 `hf_utils.py:79-88` 里的规则是：有 `shard_index` 时固定拼成 `shard-{shard_idx:0>5}-model-{cpt_idx:0>5}-of-{num_files:0>5}.safetensors`。于是保存阶段每个 rank 固定写出一个 `shard-0000N-model-00001-of-00001.safetensors`，不会在此时按 `fqn_to_index_mapping` 拆出多个分桶文件，这和功能测试第 1000、1001 行的断言完全对上。

真正把"分片"语义保存下来的是 [filesystem.py:437-535](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/filesystem.py#L437-L535) 里的 safetensors 写入分支：

```python
# nemo_automodel/components/checkpoint/_backports/filesystem.py:452-479（节选）
# Build the custom DCP sharding metadata (per-key saved offsets).
metadata_dict = {
    wi.index.fqn: {"saved_offsets": wi.tensor_data.chunk.offsets} for wi in ordered_tensor_w
}

# Build the safetensors header up-front so we can stream raw tensor bytes without
# materializing the full file in memory (safetensors.torch.save returns a full bytes blob).
header: dict[str, Any] = {}
tensor_data_offsets: dict[str, tuple[int, int]] = {}
data_offset = 0
for wi in ordered_tensor_w:
    assert wi.tensor_data is not None
    nbytes = _item_size(wi)
    header[wi.index.fqn] = {
        "dtype": _to_safetensors_dtype_str(wi.tensor_data.properties.dtype),
        # SAFETENSORS entries store the chunk payload; global shape is
        # reconstructed via CUSTOM_METADATA_KEY (saved_offsets) at load time.
        "shape": [int(s) for s in wi.tensor_data.chunk.sizes],
        "data_offsets": [data_offset, data_offset + nbytes],
    }
    tensor_data_offsets[wi.index.fqn] = (data_offset, nbytes)
    data_offset += nbytes

header["__metadata__"] = {
    CUSTOM_METADATA_KEY: json.dumps(metadata_dict),
    DCP_VERSION_KEY: str(HF_DCP_VERSION),
    "format": "pt",
}
```

这段是本文标题里"隔着什么"最直接的答案。`header` 里每个张量的 `shape` **不是全局形状，而是这个 rank 持有的 chunk 形状**；全局形状被拆成了"chunk 形状 + `saved_offsets`"两部分，后者放在 `__metadata__` 的 `DCP_SHARDING_INFO` 键下。`CUSTOM_METADATA_KEY` 与 `DCP_VERSION_KEY` 定义在 `hf_utils.py:25-40`，分别是 `"DCP_SHARDING_INFO"` 和 `"DCP_VERSION"`；`saved_offsets` 来自 DCP `WriteItem.tensor_data.chunk.offsets`，也就是这个 chunk 在全局张量中的多维起始坐标。当前实现与 PyTorch 2.10 的 `torch.distributed.checkpoint._hf_utils` 使用同一个分片偏移元数据键名 `DCP_SHARDING_INFO`，在标准 dtype 下可以互读；不过上游 `HuggingFaceStorageReader` 依赖 `safetensors.torch._TYPES`，尚未识别部分量化 checkpoint 的 FP8 scale dtype（例如 `F8_E8M0`），这类场景仍需回退到 in-tree 的 `_HuggingFaceStorageReader`（见 `checkpointing.py:2003-2020`）。

另外，header 是先构造、按 `ordered_tensor_w` 顺序写入，再把 loader 产出的张量按同样顺序流式写进文件体，避免把整个文件在内存里拼成 bytes。对 15.625 MiB 的 embedding，header 只占几百字节，文件体是该 rank 的 7.8125 MiB chunk；读取方只要 seek 到 `data_offsets[0] + header_size` 就能拿到这段字节。`_HuggingFaceStorageWriter.finish` 在 `save_sharded` 且没有 `consolidated_output_path` 时直接 `return`，所以模型目录不会出现 DCP `.metadata`，这与前面功能测试的断言一致。

## 从 shard 到 HuggingFace：consolidation 在做什么

### 谁在什么时候触发合并

`save_model` 里的三条路线背后是三个入口：同步全 rank 走 `consolidate_safetensors_files_on_every_rank`，异步走 `_schedule_deferred_consolidation` 启动的线程，单 rank 走 writer 的 `finish()`。`_schedule_deferred_consolidation` 的线程体只有三件事，其中第一件就是等待上传完成：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1449-1473（节选）
def _consolidate() -> None:
    try:
        if future is not None:
            future.upload_completion.result()
        consolidate_safetensors_files_on_every_rank(
            input_dir=model_dir,
            output_dir=consolidated_dir,
            fqn_to_index_mapping=fqn_to_index_mapping,
            num_threads=5,
            use_staging=self.config.staging_dir is not None,
            staging_dir=self.config.staging_dir,
            fqn_to_dtype_mapping=fqn_to_dtype_mapping,
            process_group=process_group,
        )
        if self.config.diffusers_compatible and is_rank_0():
            _maybe_rename_index_for_diffusers(consolidated_dir)
        if is_rank_0():
            logger.info("Successfully exported consolidated HF safetensors to %s.", consolidated_dir)
    except BaseException as e:  # Re-raised on the main thread in async_wait.
        self._consolidation_error = e

self._consolidation_thread = threading.Thread(
    target=_consolidate, name="hf-safetensors-consolidation", daemon=True
)
self._consolidation_thread.start()
```

这条线程在**每个 rank** 上都会启动，collective 跑在 `Checkpointer.__init__` 里创建好的专用 Gloo 组上；`async_wait` 先等模型和 optimizer 的 `upload_completion`，再 `join` 这个线程，并把后台捕获的异常重新抛到主线程。同步路径则在 `save_model` 里直接调同一个函数，会阻塞当前训练循环。单 rank 路径交给 writer 的 `finish()`，而 PyTorch DCP 在 `state_dict_saver.py` 的 `all_reduce` 里只让 coordinator（rank 0）执行 `finish_checkpoint`，所以 `single_rank_consolidation=True` 时确实只有 rank 0 在合并，与全 rank 并行合并属于两种不同的工作分配模式。

一个容易忽略的调用顺序是：`base_recipe` 在保存前先 `async_wait()`，训练循环里上一次 checkpoint 的 async 上传和延迟合并都会在这里被等完，然后才进入下一次 DCP 写入：

```python
# nemo_automodel/recipes/base_recipe.py:256-258
# Wait for any in-flight checkpoint (async case) to complete
self.checkpointer.async_wait()
self.checkpointer.lifecycle.complete_pending()
```

这条等待保证覆盖写同一路径时的正确性：`save_model` 自身不会在写之前检查 `_model_ctx.future`，如果调用方连续保存而不先 `async_wait`，新的 future 会覆盖旧的，旧上传仍在后台写同一批文件。

### 为什么输出文件是这些：索引映射的生成

consolidation 的输出文件划分由 [`_maybe_build_consolidated_index`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1785-L1903) 决定。它的逻辑可以概括成：如果缓存里能定位到原始 HF checkpoint 的 `model.safetensors.index.json`，就沿用原始文件的 FQN→shard 编号；再把原 checkpoint 里有、当前模型不持久化的 buffer 与 tied `lm_head` 删掉，把新出现的参数放到最后一个 shard；如果找不到原始 HF 索引，就按 `_DEFAULT_HF_CONSOLIDATED_SHARD_SIZE_BYTES = 5 GiB` 按张量大小贪心划分。

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1802-1825（节选）
if not _should_write_hf_metadata(self.config):
    return None
model = model_state.model[0]
excluded_keys: set[str] = set()
# we first need to find the FQN -> .safetensors mapping
reference_path = _get_hf_safetensors_reference_path(
    self.config.model_cache_dir,
    self.config.model_repo_id,
)
if reference_path:
    # HF VLM models may contain a special checkpoint mapping attribute
    fqn_to_file_index_mapping = get_fqn_to_file_index_mapping(
        reference_path, getattr(model, "_checkpoint_conversion_mapping", None)
    )
    model_part = model_state.model[0]
    config = getattr(model_part, "config", None)
    model_type = getattr(config, "model_type", None)
    pre_shard_hf_state_dict_keys = (
        getattr(model, "_pre_shard_hf_state_dict_keys", None) or self.config.model_state_dict_keys
    )
    ...
```

这里有一个跨 PP 的细节：`pre_shard_hf_state_dict_keys` 和 `_collect_global_tensor_sizes(state_dict, self.pp_group)` 用来让每个 PP stage 看到全局的键集合与大小，避免索引映射只在某个 stage 上完整；`_collect_global_tensor_sizes` 的 collective 必须由所有 PP rank 同样参与，否则会出现一侧等待另一侧的 hang。除了移除 non-persistent buffers 并追加新 key 外，这段逻辑还处理了 tied `lm_head` 是否真的位于本地（`has_local_tied_lm_head`），以及 PP 下必须保留最后一个 stage 的 `lm_head` 这两类边界。

新 key 默认落到 `default_index = max(fqn_to_file_index_mapping.values())`，也就是最后一个输出 shard；没有映射时回退到 `default_index = 1`。这意味着微调时新增的 task head、或原始 HF 索引里没有的 buffer，会和最后一个原始 shard 挤在同一个文件里，而不是自动生成新 shard。这不是错误，但做 HF 兼容性对账时要想到：`model.safetensors.index.json` 里的 `weight_map` 可能和原始模型的切分不同。

### 从 shard header 推回全局形状

合并的第一步是扫描 `input_dir` 下所有 `*.safetensors`，解析 header 并求全局形状（[consolidate_hf_safetensors.py:270-343](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L270-L343)）：

```python
# nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py:293-318
for file_data in input_files_data.values():
    safetensors_metadata = file_data.metadata
    dcp_sharding_info = _get_dcp_custom_metadata(safetensors_metadata)
    if not dcp_sharding_info:
        raise ValueError(
            "No DCP custom metadata found in safetensors file. The file must be saved with DCP to be consolidated."
        )

    for key, val in safetensors_metadata.items():
        if key == DEFAULT_EXTRA_METADATA_KEY:
            continue

        # Get the shape of this tensor shard and its offset in the full tensor
        sizes = val[SHAPE_KEY]
        offsets = dcp_sharding_info[key][SAVED_OFFSETS_KEY]

        if key not in fqn_to_size_mapping:
            # First time seeing this tensor - calculate its full size by adding offsets to dimensions
            cur_size = [size + offset for size, offset in zip(sizes, offsets)]
            fqn_to_size_mapping[key] = (cur_size, val[DTYPE_KEY])
        else:
            # We've seen this tensor before - update its size if this shard extends beyond current known dimensions
            cur_size = fqn_to_size_mapping[key][0]
            for i in range(len(sizes)):
                cur_size[i] = max(cur_size[i], sizes[i] + offsets[i])
```

这里全局形状完全由现存 shard 的 header 反推：对每个 FQN，先取 `chunk_shape + saved_offsets`，再对多次出现的同一 FQN 取各维最大值。它不需要 DCP 的 `.metadata`，因此模型路径不需要写 `.metadata`；但也意味着它只相信扫描到的文件，没有独立的"全局形状声明"可供对账。对 embedding 的两个 `[16000,256]` shard，第一片给出 `[16000,256]`，第二片 offset `[0,256]` 给出 `[16000,512]`，最大值即 `[16000,512]`；如果第二片不存在，推算结果会变成 `[16000,256]`，而不是报错。这一点在"正确性边界"一节会用一个最小 CPU 实验说明。

同一套规则也用于 `_write_overall_metadata_file_from_shards`（`consolidate_hf_safetensors.py:712-745`）：它不依赖 `consolidate_safetensors_files` 返回的 `_OutputFileData`，而是直接重扫 `input_dir` 下的输入 shard header 计算 `total_size` 与 `weight_map`，所以分布式合并时 rank 0 不需要把各 rank 的输出信息 `all_gather` 回来。

### 把 chunk 搬进完整张量：mmap、子张量写入与 dtype

形状确定之后，`_process_output_file`（[consolidate_hf_safetensors.py:401-471](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L401-L471)）为每个输出张量分配完整缓冲区，遍历所有输入 shard，用 `mmap` 读出 chunk，再按 `saved_offsets` 写进缓冲区：

```python
# nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py:416-471（节选）
with open(output_file, "wb") as output_stream:
    metadata = _compute_safetensors_metadata_and_offsets(output_data)
    _write_safetensors_header(output_stream, output_data, metadata)
    sorted_tensors = sorted(output_data.fqn_data.items(), key=lambda x: x[1].offset_in_file)

    # Process each tensor in sequential output order
    for tensor_fqn, tensor_fqn_data in sorted_tensors:
        full_tensor_mv = memoryview(
            bytearray(math.prod(tensor_fqn_data.shape_in_file) * tensor_fqn_data.source_dtype_size)
        )

        # Process each input safetensors file
        for safetensors_file in input_files_data.keys():
            file_metadata = input_files_data[safetensors_file].metadata
            input_metadata_size = input_files_data[safetensors_file].metadata_size

            if tensor_fqn not in file_metadata.keys():
                continue

            metadata = file_metadata[tensor_fqn]
            data_offsets = metadata[DATA_OFFSETS_KEY]
            data_to_write = _read_tensor_data_mmap(
                safetensors_file,
                data_offsets[0],
                data_offsets[1],
                input_metadata_size,
            )
            fqn_custom_metadata = _get_dcp_custom_metadata(file_metadata)[tensor_fqn]
            offsets_of_tensor_being_read = fqn_custom_metadata[SAVED_OFFSETS_KEY]
            _write_sub_tensor_to_file_optimized(
                full_tensor_mv,
                data_to_write,
                tensor_fqn_data.source_dtype_size,
                tensor_fqn_data.shape_in_file,
                offsets_of_tensor_being_read,
                metadata[SHAPE_KEY],
            )

        if tensor_fqn_data.source_dtype_str == tensor_fqn_data.dtype_str:
            output_stream.write(full_tensor_mv)
        else:
            output_stream.write(
                _cast_tensor_bytes(
                    full_tensor_mv,
                    tensor_fqn_data.shape_in_file,
                    tensor_fqn_data.source_dtype_str,
                    tensor_fqn_data.dtype_str,
                )
            )
```

逐步看：`_compute_safetensors_metadata_and_offsets` 先按输出文件内张量顺序排好 `data_offsets` 并写入 header；然后每个张量分配一块 `full_shape × source_dtype_size` 的 `bytearray`；遍历所有 shard 文件，对包含该 FQN 的文件用 `mmap` 读对应区间，再调用 `_write_sub_tensor_to_file_optimized` 把子张量写到 `full_tensor_mv` 的正确多维位置。这里的 `_write_sub_tensor_to_file_optimized` 会按最内层连续元素数尽量批量拷贝字节：对按行切分的张量，最内层维是连续的，因此多数情况下可以整行拷贝，而不是逐元素循环；完整实现见 `consolidate_hf_safetensors.py:536-614` 与 `_calculate_max_contiguous_elements`（同文件 614 行起）。最后一步比较 source dtype 与目标 dtype：如果原始 HF 索引给出了不同的 dtype（`fqn_to_dtype_mapping` 或显式 `cast_dtype`），就在写盘前做一次 cast，否则直接写原始字节。

输出文件的 header 由 `_write_safetensors_header` 写入，每个张量记录的是**全局形状**和完整偏移，所以合并后的文件是标准 HF safetensors。整个流程最后调用 `_write_overall_metadata_file`，把每个 FQN 映射到 `model-0000X-of-0000Y.safetensors`，再把 `total_size` 写成所有输出张量的 `numel × output_dtype_size` 之和。这个 `total_size` 是"张量字节数"口径，不含 header；用前面的两卡例子、两个输出文件的话，大约就是 16.125 MiB 对应的字节数，而不是文件系统占用。

### 并行度由输出 shard 数决定

`consolidate_safetensors_files_on_every_rank`（[consolidate_hf_safetensors.py:992-1131](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py#L992-L1131)）按输出文件的 shard 编号在 rank 间分配工作：

```python
# nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py:1054-1069
indices_for_this_rank: list[int] = []
operation = "preparing assigned output shards"
local_exception: Exception | None = None
local_failure: str | None = None
try:
    # Find all unique indices in the mapping
    unique_indices = set(fqn_to_index_mapping.values())

    # Distribute indices across ranks
    for idx in unique_indices:
        # Output shard indices are 1-based. Assign shard 1 to rank 0.
        if (idx - 1) % world_size == rank:
            indices_for_this_rank.append(idx)

    # Filter the fqn_to_index_mapping to only include tensors for this rank
    filtered_mapping = {fqn: idx for fqn, idx in fqn_to_index_mapping.items() if idx in indices_for_this_rank}
```

输出 shard 编号是 1-based 的，代码通过 `(idx - 1) % world_size == rank` 将 1 号 shard 固定分配给 rank 0：例如在 `world_size=4` 时，rank 0 负责 shard 1、5，rank 1 负责 shard 2、6（若直接按 `idx % world_size == rank` 取模，rank 0 分到的会是 shard 4、8）。分配之后，每个 rank 只把分配给自己的 FQN 填进 `_consolidate_safetensors_files`；如果 `unique_indices` 只有一个（比如没有原始 HF 索引、或原始模型只有一个文件），那么只有一个 rank 会真正合并，其他 rank 在同步点空等。随后的错误汇总与索引写出也无需用 `all_gather_object` 传输 `_OutputFileData`：

```python
# nemo_automodel/components/checkpoint/_backports/consolidate_hf_safetensors.py:1103-1122
# Doubles as a barrier: the index must not be published before every rank has written
# its assigned shards.
_raise_if_any_rank_failed(local_exception, local_failure, distributed, rank, world_size, process_group)

# Write overall model.index.safetensors.json file with weight map (rank 0 only)
local_exception = None
local_failure = None
if rank == 0:
    try:
        _write_overall_metadata_file_from_shards(
            input_dir,
            output_dir,
            fqn_to_index_mapping,
            cast_dtype,
            fqn_to_dtype_mapping,
        )
    except Exception as exc:
        local_exception = exc
        local_failure = f"rank {rank} while writing the consolidated safetensors index: {type(exc).__name__}: {exc}"
_raise_if_any_rank_failed(local_exception, local_failure, distributed, rank, world_size, process_group)
```

第一处 `_raise_if_any_rank_failed` 先 `all_gather_object` 收集所有 rank 的失败描述，既汇总错误又充当 barrier，保证每个 rank 写完自己的 shard 之后 rank 0 才去写索引；第二处再对写索引这一步做一次同样的错误同步。rank 0 通过重扫 `input_dir` 下的 shard header 写出总索引，避免了对 `_OutputFileData` 做跨进程 pickle 传输。

`num_threads` 的调用值也值得注意：`save_model` 传入的是常数 `5`（`checkpointing.py:732`）。真正控制跨进程文件级并行的是 rank 分配，`num_threads` 只控制单个 rank 内部处理多个输出文件的线程池；如果只有一个输出文件，`num_threads=5` 也无法提高文件级并发度。这也解释了为什么 AutoModel 会在 `save_consolidated=every` 且估算模型体积超过 50 GiB 时打印警告：合并的开销和等待时间可能让 GPU 空转。

下图把前面两卡 FSDP2 示例的 SafeTensors 物理布局、consolidation 几何重构、分布式分片分配以及缺失 shard 时的静默截断边界收拢到一张视图里：

<div align="center">
  <img src="./pics/shard-header-to-consolidation.svg" alt="SafeTensors 分片物理布局、Consolidation 几何重构与缺失分片静默截断边界图" width="100%">
</div>

## 加载与重分片：谁真正做了 reshard

### load_model 的分叉

`load_model`（[checkpointing.py:823-1211](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L823-L1211)）比 `_do_load` 长得多，因为初始化加载（`is_init_step=True`）和训练中断恢复走的是不同路径。后者通常是 `model_path` 指向某次 checkpoint 的 `model/` 目录，`is_safetensors=True`；前者可能指向原始 HF snapshot，甚至是旧 `.bin` checkpoint。决定是否走 DCP 直读的关键是"目标张量能不能直接接收 DCP 写进来的数据"：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:890-914（节选）
is_safetensors = _is_safetensors_checkpoint(model_path)
is_custom_model = _is_custom_model(model_state.model[0])
if torch.distributed.is_initialized():
    world_size = torch.distributed.get_world_size()
else:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
state_dict_adapter = getattr(_unwrap_ddp_model(model_state.model[0]), "state_dict_adapter", None)
uses_standard_hf_state_dict = state_dict_adapter is None
can_use_low_memory_dcp = not should_dequantize_base_checkpoint and (
    uses_standard_hf_state_dict
    or (isinstance(state_dict_adapter, StateDictAdapter) and state_dict_adapter.supports_low_memory_dcp_load)
)
safetensors_requires_full_cpu = (
    is_safetensors and not can_use_low_memory_dcp and (not is_custom_model or world_size == 1)
)
```

当 `is_init_step`、只有一个 model part、且遇到 `.bin` 或"不能走低内存 DCP 的自定义模型 safetensors"时，走 `_load_hf_checkpoint_preserving_dtype` 的整模型 CPU mmap 路径；否则走 DCP 直读。这个分叉的原因是自定义模型的 `from_hf` 可能需要把 HF 权重先转成 native 布局，或量化基础权重需要保留原始 dtype，无法让 DCP 直接把字节写进目标张量；对于标准 HF 键或声明了 `supports_low_memory_dcp_load` 的 adapter，DCP 可以把 checkpoint 切片直接复制到目标 DTensor 的本地 shard，省掉一份完整 CPU 副本。

标准 DCP 直读路径会先 `state_dict = model_state.state_dict()` 得到目标分片，再调用 `_maybe_adapt_state_dict_to_hf(..., for_checkpoint_load=True)`，然后 `_do_load`：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1634-1644
# Both model and optimizer loading is done in this function.
is_model = _is_model_checkpoint_path(path)
# PEFT loading is broadcasted from rank0 so it is a special case
if self.config.is_peft and is_model and (not is_init_step):
    state_dict = _load_safetensors(_adapter_path(path))
else:
    storage_reader = _maybe_msc_reader(path, storage_reader)
    process_group = getattr(self, "process_group", None)
    process_group_kwargs = {"process_group": process_group} if process_group is not None else {}
    dcp.load(state_dict, checkpoint_id=path, storage_reader=storage_reader, **process_group_kwargs)
return state_dict
```

这段加载路径有三个关键细节：第一，PEFT 加载由每个 rank 调用 `_load_safetensors` 读同一份 `adapter_model.safetensors`，是否从 rank 0 广播交由 `ModelState.load_state_dict` 的 `StateDictOptions` 控制（当 `process_group is None` 时 `broadcast_from_rank0=True`，传入 `process_group` 时各 rank 独立加载，见 `stateful_wrappers.py:494-513` 与 `checkpointing.py:1190-1194`）。第二，`dcp.load` 没有显式传 `DefaultLoadPlanner`，使用的是 DCP 默认 planner。第三，`storage_reader` 的选择分两层：非 init、无 `key_mapping` 时优先用 PyTorch 上游的 `torch.distributed.checkpoint.hf_storage.HuggingFaceStorageReader`，因为它的 `safetensors.get_slice` 可以只读本地 shard 需要的字节；init step 或需要 key mapping 时则使用 in-tree 的 `_HuggingFaceStorageReader`（`checkpointing.py:1999-2020`），它扩展了 `DTYPE_MAP` 以兼容量化权重中的 `F8_E8M0`、`F8_E5M2` 等 scale dtype。

### Reshard 不是 Checkpointer 自己算的

重分片（reshard）的核心工作由 PyTorch DCP 完成，而不是由 Checkpointer 自己计算。Checkpointer 把带 DTensor 的目标 state dict、checkpoint 路径和 storage reader 交给 `dcp.load`，再由 DCP planner 对比 `TensorStorageMetadata` 的 chunks 与目标 DTensor 的 placement，生成每个 rank 的读计划；`_HuggingFaceStorageReader.read_metadata`（in-tree 版，`hf_storage.py:394-466`）把每个 shard 的 chunk offset 和 shape 还原成 `TensorStorageMetadata`，`read_data` 再按 `storage_offsets/lengths` 读取并写入目标张量。因此"mesh-aware"在这里的实际含义是：保存和加载都保留了全局 FQN 与全局坐标，换 DP/TP 切分时 DCP 能按 FQN 和新 placement 重新算每个 rank 要读哪些字节；换 PP 时，每个 PP stage 的模型 part 只持有本 stage 的 FQN，DCP 也按本地目标集合读取。Checkpointer 负责把正确的进程组、PP group、`moe_mesh` 和 PEFT 收集范围传下去，而不是自己实现一个 reshard 算法。

保存阶段也一样：`Checkpointer` 的 `__init__` 接收 `dp_rank/tp_rank/pp_rank/moe_mesh/process_group/pp_group`，但模型分片完全由 DTensor 的 `chunk.offsets` 和 `chunk.sizes` 决定；`dp_rank` 等三个整数只用于辅助状态文件名，`moe_mesh` 用于 MoE adapter 的 `from_hf/to_hf`，`pp_group` 用于收集 PP 各 stage 的全局键集合（索引构建）和聚合 PEFT adapter。5D mesh 的形状 `(pp, dp_replicate, dp_shard, cp, tp)` 在 `mesh_utils.py:322-340` 里构造；checkpoint 层消费它的产物，而不是重新推导它的坐标。

### 正确性边界：shard 缺失、key 不匹配与 PEFT

先说最实际的边界：由于模型 shard 目录没有 DCP `.metadata`，全局形状只由现存 shard header 反推，缺一个 shard 时不会在 shape 计算阶段报错。我用当前 `consolidate_hf_safetensors.py` 的 `consolidate_safetensors_files` 做了一个最小 CPU 实验（可复算脚本见同目录 [codes/check_consolidation_geometry.py](./codes/check_consolidation_geometry.py)）：把 `w`（4×4 int64）按列切成两个 4×2 shard，并配一个只在 shard 0 中的 `b`；完整合并得到 `w.shape == (4,4)`、`w` 与原始值逐元素相等，`model-00001-of-00001.safetensors` 加索引正常生成（`total_size = 160` 字节）；删掉 shard 1 再合并，函数没有抛错，输出 `w` 变成 `(4,2)`，内容等于原始 `w` 的左半。相比之下，启用 DCP `.metadata` 的路径（例如 `torch_save` 格式或 optimizer）会在 metadata 中保存完整 chunk 列表；而 safetensors 模型路径的"可恢复"依赖文件集合完整，在手工搬迁 checkpoint 或断点续传前需要自行校验 shard 文件数。

第二类边界是键集合与别名关系。`load_model` 对 `allow_checkpoint_key_subset=False` 的普通加载会统计 missing/unexpected 并告警，但真正让 `set_model_state_dict` 报错的是 `strict` 参数；当前代码在存在多个 model part、state dict adapter 或显式允许子集时把 `strict` 设为 `False`，其余情况 `strict=True`。HF tied-embedding checkpoint 常常不写 `lm_head.weight`，AutoModel 为此做了 `materialize_missing_tied_lm_head` 和"把 lm_head 的目标张量临时换成 embedding 源键"的兼容逻辑（`checkpointing.py:1013-1080`）；共享参数也可能只保存一个别名（`checkpointing.py:1082-1092`）。这些兼容不是"任何缺键都能加载"：当 `allow_checkpoint_key_subset=True` 时，如果 checkpoint 的键一个都对不上模型，或者 checkpoint 含有模型没有的键（例如用 LLM recipe 去加载 VLM checkpoint），会直接 raise，避免静默半加载。

第三类边界是 PEFT 的保存/加载语义。`ModelState.state_dict()`（[stateful_wrappers.py:401-465](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/stateful_wrappers.py#L401-L465)）在 PEFT 下会按拓扑选路径：如果设置了 `pp_group`，或模型存在 EP/量化模块，就逐个 `named_parameters` 收集 `requires_grad` 的参数并 `full_tensor()`，再对 `pp_group` 做 `all_gather_object` 合并各 stage 的 adapter；否则用 DCP 的 `full_state_dict=True, cpu_offload=True, ignore_frozen_params=True`。收集完只保留名字中含 `lora_` 的键，随后加 `base_model.model.` 前缀并处理 DoRA 键名。这几步说明了当前 PEFT checkpoint 的边界：它面向 LoRA 类 adapter，非 `lora_` 命名的可训练参数会被过滤掉；如果模型加了非 LoRA 的 PEFT 层，保存结果不会包含它们。PP 下 adapter 必须跨 stage 聚合（[stateful_wrappers.py:160-231](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/stateful_wrappers.py#L160-L231)），否则磁盘上的 `adapter_model.safetensors` 只有当前 stage 的层；这套聚合只发生在保存前的 `ModelState` 里，不在 DCP writer 里。

PEFT 加载时，`_do_load` 让每个 rank 读完整 adapter；`ModelState.load_state_dict` 对普通 PEFT 用 `set_model_state_dict` 加 `full_state_dict=True`，对 EP 模型绕过 DCP 直接按名称赋值；如果 `pp_group` 下每个 stage 只有自己的 adapter 层，它会按 FQN 匹配本地参数并跳过不属于自己的。PEFT 的配置落盘由 `PeftAddon.pre_save` 负责：rank 0 写 `adapter_config.json`、`automodel_peft_config.json`、tokenizer 与自定义模型代码，并做 barrier（`addons.py:257-295`）。`_get_hf_peft_config` 会跨所有本 rank 的 model part（而不只是 `model[0]`）提取 `target_modules`，并处理 `target_parameters`、`use_dora` 与 `base_model_name_or_path`；这些 metadata 影响的是 HF PEFT 侧能否正确重建 adapter，不属于权重分片逻辑。

## PEFT、async 与离线出口：三条旁路

除了主链，保存还有三条和 DCP 主路径并行的出口，它们分别解决不同的工程问题。

**PEFT 旁路**解决的是"adapter 很小、格式由 HF PEFT 定义"。[`Checkpointer.__init__`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L547-L611) 只在 `is_peft=True` 时注册 [`PeftAddon`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/addons.py#L249-L298)，且 `_should_write_hf_metadata` 返回假，所以 PEFT 不会写 `.hf_metadata`、不会生成 consolidated 目录；模型保存直接走 `_do_save` 的 rank 0 分支（[checkpointing.py:1666-1671](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1666-L1671)），optimizer 仍走 DCP 的 `optim/`（`SaveConsolidatedMode` 对 PEFT 没有意义）。配置层还会拦截 `is_peft` 与 `torch_save` 的组合：`CheckpointingConfig.__post_init__`（`config.py:151-157`）遇到这种组合时会打印 warning，把 `model_save_format` 改为 `safetensors`，并把 `save_consolidated` 设为 `FINAL`。

**async 旁路**解决的是"训练不想等 I/O"。`is_async=True` 时，`Checkpointer.__init__` 为 model 和 optimizer 各建一个 `DefaultStager` 和 Gloo 进程组，`_do_save` 调 `dcp.async_save`；保存接口立即返回，`save_model` 随后在 `single_rank_consolidation=False` 时走 `defer_consolidation` 启动后台合并线程（[checkpointing.py:1421-1484](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1421-L1484)），若开启 `single_rank_consolidation=True` 则交由 writer 的 `finish()` 在 coordinator 上合并。`async_wait` 负责等两个 `upload_completion`、释放 stager 并 `join` 合并线程：

```python
# nemo_automodel/components/checkpoint/checkpointing.py:1400-1412
def async_wait(self) -> None:
    """
    Wait for the async save (and any deferred consolidation) to finish.
    """
    if self._model_ctx.future is not None:
        self._model_ctx.future.upload_completion.result()
        self._model_ctx.future = None
        self._release_async_stager(self._model_ctx)
    if self._optim_ctx.future is not None:
        self._optim_ctx.future.upload_completion.result()
        self._optim_ctx.future = None
        self._release_async_stager(self._optim_ctx)
    self._join_deferred_consolidation()
```

`maybe_wait_for_staging` 只等 `staging_completion`，它对应"源张量已经被拷进 staging buffer，可以安全释放显存"的时点，不等上传与合并；`base_recipe` 在 `wait_for_staging=True` 时于 checkpoint 收尾阶段调用它，作用是把 staging 与后面的 config 写入、barrier 重叠。`finalize()` 则在训练结束时依次执行 `async_wait`、`lifecycle.complete_pending()` 与 `close()`；`close()` 还会销毁为本 checkpointer 创建的 Gloo 组和 stager。

下图按执行角色与时间槽对照了异步延迟合并（含 `ctx.stager` 预创建、释放与重建周期）、同步全 rank 合并以及单 rank 合并三种时序：

<div align="center">
  <img src="./pics/async-and-consolidation-timeline.svg" alt="异步延迟合并（含 ctx.stager 生命周期）、同步全 rank 合并与单 rank 合并时序对比图" width="100%">
</div>

**离线出口**解决的是"训练时不想为合并付代价"。在所有非 PEFT 的 safetensors 保存中（只要 `_should_write_hf_metadata(self.config)` 且 `is_rank_0()` 成立，见 [checkpointing.py:709](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L709) 与 [checkpointing.py:1706-1767](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1706-L1767)），`_maybe_write_offline_consolidation_script` 都会在 `model/` 下写出 `consolidate.sh`，脚本默认以 `NPROC_PER_NODE=1 NUM_THREADS=5` 调用 [`tools/offline_hf_consolidation.py`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/tools/offline_hf_consolidation.py#L198-L212)，支持通过 `CAST_DTYPE=bf16` 指定浮点转换；它读取 `.hf_metadata/fqn_to_file_index_mapping.json` 与可选的 `fqn_to_dtype_mapping.json`，在 `NPROC_PER_NODE > 1` 时用 `torchrun` 启动多进程运行同一套 `consolidate_safetensors_files_on_every_rank`。当 `save_consolidated="false"`，或者 `save_consolidated="final"` 且 `is_final_checkpoint=False` 时，`_should_write_consolidated_safetensors`（[checkpointing.py:450-456](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L450-L456)）返回 `False`，`save_model` 只保留分片与 `.hf_metadata/`；当 `save_consolidated="final"` 且 `is_final_checkpoint=True` 时，`_should_write_consolidated_safetensors` 返回 `True`，**自动执行 consolidation**；而 [`_maybe_log_final_offline_consolidation_hint`](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/checkpoint/checkpointing.py#L1769-L1783) 仅在 `save_consolidated == SaveConsolidatedMode.FALSE` 且 `is_final_checkpoint=True` 时在 rank 0 打印提示，提醒用户按需执行 `bash .../consolidate.sh`。

还有一条容易忽略的配置分支：`model_save_format="torch_save"` 时 `_get_storage_writer` 不返回自定义 HF writer，模型权重走默认 DCP writer；`__post_init__` 会警告 `save_consolidated` 被忽略，并提示训练后用 `scripts/export_llm_dcp_to_hf.py` 导出。因此"DCP shard"可以落成 safetensors 或标准 `.distcp`，而 HF 可读输出在 AutoModel 里统一由 consolidation 或导出脚本生成。

## 代价、边界与未验证项

把上面的机制收拢成一张表，可以更清楚每个设计选择把代价放在了哪里：

| 边界 | 机制 | 代价或后果 |
| --- | --- | --- |
| 模型 shard 缺文件 | 全局形状由现存 shard 的 `max(shape + saved_offsets)` 反推；模型目录无 DCP `.metadata` | 缺 shard 可能被静默合并成较小张量；本地 CPU 实验已验证这一行为，生产上应在搬迁/恢复前校验 shard 文件数与 header 中的 FQN/offset 覆盖 |
| HF 可读性 | 需要完整张量、`model.safetensors.index.json`、config/tokenizer | 必须跑 consolidation；只拿 `shard-*.safetensors` 直接给 `from_pretrained` 不可用 |
| 合并 I/O | 每个被分配输出文件的 rank 都要读取该文件涉及的所有输入 shard，写满输出文件 | 没有原始 HF 多 shard 索引时只有一个输出文件，只有一个 rank 干活；`num_threads` 只能加速单 rank 内多文件，不能替代多 shard 分布 |
| 同步合并 | `save_consolidated=every` 在每次保存后阻塞当前训练循环 | 大模型上 GPU 可能空转；源码在估算体积超过 50 GiB 时提示改用 `final` 或 `false` + 离线脚本 |
| 异步合并 | 后台线程等 `upload_completion` 后在专用 Gloo 组上跑同一套合并；`async_wait` 汇总错误 | 训练必须周期性 `async_wait` 或在下次保存前调用；否则 future 覆盖、错误延迟到主线程才抛出 |
| 单 rank 合并 | `single_rank_consolidation=True` 让 writer 在自己的 `finish()` 里合并；DCP 只在 coordinator 上执行 `finish` | 适合受限文件系统，但只有 rank 0 做重 I/O；该路径的分布式错误同步弱于全 rank 路径 |
| PEFT | adapter 跳过 DCP；rank 0 写单文件；PP 下先跨 stage 聚合；只保留 `lora_` 参数 | 非 LoRA 命名的可训练参数可能不会被保存；HF PEFT 加载依赖 `adapter_config.json` 的 target modules 正确 |
| 加载键不匹配 | `load_model` 检查 missing/unexpected，必要时兼容 tied lm_head 与共享别名 | 多 PP part / adapter / `allow_checkpoint_key_subset` 下 `strict=False`，错误可能只表现为 warning；不对应架构会 raise |
| 重分片 | 依赖 DCP planner 与 DTensor 目标 placement；Checkpointer 只传 group/rank | 换 DP/TP 通常由 DCP 处理；PP 下每个 stage 只持有本地 FQN，跨 stage 的完整模型仍需同构加载；不同 world size 的边界未在本地验证 |
| `save_consolidated` 默认值 | 默认 `"final"`，只在 `is_final_checkpoint` 时导出 | 只做中断恢复的训练不会自动得到 HF 可读输出；需要显式设 `every` 或事后跑脚本 |

本文的实证范围覆盖 NeMo AutoModel 固定源码走读、PyTorch 2.10 DCP/HF reader 源码对照以及本地 CPU 上的合成 shard 几何检查（[codes/check_consolidation_geometry.py](./codes/check_consolidation_geometry.py)），未在多卡 GPU 上执行真实训练保存与恢复。多卡真实 DTensor chunk 与 consolidation 输出的逐元素一致性、PP 不同 stage 数互加载、`single_rank_consolidation` 与 async 的组合、`staging_dir` 回退，以及 in-tree 与上游 `HuggingFaceStorageReader` 在全部量化 dtype 上的一致性，均属未实测项。

如果只记住一句话：**DCP 负责让每个 rank 只写自己的 chunk 并附上全局坐标，consolidation 负责把这些坐标还原成完整张量；两者之间的契约是 SafeTensors header 里的 chunk shape 与 `DCP_SHARDING_INFO.saved_offsets`，而不是 DCP 的 `.metadata`。**

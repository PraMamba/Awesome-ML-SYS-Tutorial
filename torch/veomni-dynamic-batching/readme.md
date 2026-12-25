# VeOmni的序列长度均衡：动态batching、Ulysses与Group GEMM

前段时间我在看VeOmni的训练吞吐时，被一件事卡住了：同一份数据、同一组显卡，只因为样本长度分布变了，step time和显存峰值就能差出一大截。我起初把它归因于"变长序列的padding太多"，后来沿着数据流往下读，才发现padding只是最表层的症状。一个micro-batch里到底有多少token、这些token怎么在序列维和头维之间搬运、MoE里每个专家分到多少个token，这三件事分别由动态batching、Ulysses和Group GEMM决定，而它们共享同一个变量：**长度**。

我写这篇笔记，是想把"长度"在VeOmni里经过的几道关串起来：先看数据侧怎么决定一个micro-batch的token预算，再看packing与序列并行把长度变成了哪些`cu_seqlens`和padding，接着看loss如何补偿各rank有效token数不同的情况，最后落到Ulysses的all-to-all与Group GEMM的`cumsum`。至于EP与FSDP的参数分片和显存账本，可参见[veomni-ep-fsdp-deep-dive.md](../../rlhf/sys-design/analysis/veomni-ep-fsdp-deep-dive.md)；五框架横评见[training-backend-landscape](../../rlhf/training-backend-landscape/readme.md)；本篇聚焦长度均衡与算子路径这一段。

路线图：

1. 用一笔padding账说明长度不均衡在数据、并行、算子三层分别长什么样；
2. 沿`build_native_dataloader` -> `DynBszBuffer` -> `MainCollator`看动态batching与packing在什么时机决定张量形状；
3. 看Ulysses与token加权loss如何把"每个rank长度不同"变成可通信、可求和的梯度；
4. 看MoE的token计数如何进入Group GEMM与kernel registry，并梳理checkpoint行为与实验边界。

## 1. 一笔padding账与三层长度

开始算账之前，先明确一个最朴素的对照：假设`max_seq_len=2048`、`micro_batch_size=4`，一个固定batch永远占`4 × 2048 = 8192`个token槽位。如果四条样本的有效长度是512、1024、256、2048，那么有效token只有`512+1024+256+2048=3840`，利用率是`3840/8192=46.9%`，其余4352个位置都在算padding。这里用算术示例说明padding占比。

我把样本长度换成2000条`[256, 2048]`均匀分布的合成序列，再用最小CPU模拟复算固定batch下的利用率：平均有效长度1172，利用率57.2%（由`codes/packing_sim.py`在CPU合成序列上复算）。无论哪一个数，结论都一样：只要batch里长度方差大，按"条数"而不是按"token数"组batch，就会把算力花在padding上。

但padding只是数据层的问题。沿着VeOmni的调用链往下走，同一个"长度"会在三个地方被重新解释：

| 层次 | 每个rank看到的量 | 不均衡的表现 | 本篇对应的机制 |
| --- | --- | --- | --- |
| 数据层 | 一个micro-batch的有效token数 | 固定条数时padding浪费；变长后每个micro-batch的token数仍在变 | 动态batching、greedy first-fit、batch warmup |
| 并行层 | 序列长度与`cu_seqlens`、有效token数 | 序列要按`sp_size`补齐才能切；各DP rank的有效token数不同 | packing、SP padding、token加权loss、Ulysses all-to-all |
| 算子层 | 每个专家分到的token数 | 专家负载不均，小M的GEMM难以打满 | Group GEMM、`cumsum`、EP的变长splits |

这里有一个容易被忽略的前提：**`micro_batch_size`在动态batching下不再是"每个micro-batch的样本数"，而是计算token预算的系数。** `build_native_dataloader`分别算出两个量：把`micro_batch_size`和`max_seq_len`相乘得到单个micro-batch的token预算`batching_token_len`，再用`global_batch_size // (micro_batch_size × dp_size)`算出每个optimizer step要取多少个micro-batch。因此动态batching变的是"每个micro-batch里装哪些样本"，不变的是"一个step要取多少个micro-batch"，后者就是`num_micro_batch`，也是梯度累积步数的依据。

## 2. 动态batching：buffer满了才决定打包

上一节把padding的账算到了数据层；要把这笔账变成实际的micro-batch，入口在`build_native_dataloader`。

### 2.1 入口：token预算与两种runtime

动态batching的开关是`train.dyn_bsz`，默认`True`；`train.dyn_bsz_runtime`默认`main`，可选`worker`；`data.dyn_bsz_buffer_size`在`DataArguments`里默认200；`bsz_warmup_ratio`默认0，`bsz_warmup_init_mbtoken`默认200。这些字段在[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L440-L471)与[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L1097-L1100)里定义。

真正把配置变成数值的是`build_native_dataloader`。下面这段代码决定token预算、warmup步数，以及动态batching放在主进程还是DataLoader worker：

```python
# veomni/data/data_loader.py:148-185
num_micro_batch = global_batch_size // (
    micro_batch_size * parallel_state.dp_size
)  # num_micro_batch = num accumulation steps

if dyn_bsz:
    batching_token_len = micro_batch_size * max_seq_len
    bsz_warmup_steps = int(train_steps * bsz_warmup_ratio)

    logger.info_rank0(...)
    dyn_bsz_collate_fn = collate_fn
    if dyn_bsz_runtime == "main":
        batching_strategy = TextBatchingStrategy(
            token_micro_bsz=batching_token_len,
            buffer_size=dyn_bsz_buffer_size,
            bsz_warmup_steps=bsz_warmup_steps,
            bsz_warmup_init_mbtoken=bsz_warmup_init_mbtoken,
        )

        collate_fn = UnpackDataCollator()
    else:
        dataset = DynamicBatchingSizeDataset(
            dataset=dataset,
            micro_batch_seq_length=batching_token_len,
            ready_for_micro_batch_threshold=dyn_bsz_buffer_size,
            get_length_fn=get_length_by_attention_mask_fn,
            dynamic_batching_collate_fn=dyn_bsz_collate_fn,
            save_by_idx=dyn_bsz_dataset_save_by_idx,
        )
        collate_fn = NoopDataCollator()
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_loader.py#L148-L185)

这里有三层含义。第一，`batching_token_len`是`micro_batch_size × max_seq_len`，例如`micro_batch_size=4, max_seq_len=2048`对应8192个token的预算。第二，`main`路径在配置初始化阶段将`dataloader_batch_size`设为1（[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L622-L628)），再由`build_native_dataloader`透传给`DistributedDataloader`（[data_loader.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_loader.py#L208-L215)），配合`UnpackDataCollator`把样本摊平交给主进程的`TextBatchingStrategy`；`worker`路径则把打包逻辑放进每个worker的`DynamicBatchingSizeDataset`，由`StatefulDataLoader`的per-worker状态来支持断点续训。第三，`main`路径的`num_micro_batch`由外层`DynamicBatchSizeDataLoader`串起来，`worker`路径由DataLoader的batch维度直接产出`num_micro_batch`个micro-batch。

<details>
<summary>主进程路径的元素形状</summary>

按`data_loader.py`的docstring，`dyn_bsz_runtime="main"`时数据形态依次是：dataset产出`list[dict]` -> DataLoader产出`list[dict]` -> `DynamicBatchSizeDataLoader`把每个item摊平成`dict` -> strategy返回`list[dict]`作为一个micro-batch -> trainer step拿到`list[list[dict]]`。`worker`路径则由`DynamicBatchingSizeDataset`直接产出`list[dict]`，再经`StatefulDataLoader`的batch维度组织成`list[list[dict]]`。

</details>

### 2.2 贪心first-fit与"预算不是硬上限"

缓冲区和方法都在`veomni/data/dynamic_batching.py`。`DynBszBuffer`维护`_buffer`、`_buffer_sample_lens`、`del_idxs`、`cur_idx`和`all_token_cnt`；样本长度在`append`时就预先用`attention_mask.sum()`算好，避免每次扫描重复求和。下面的`get_samples`是打包算法的核心：

```python
# veomni/data/dynamic_batching.py:55-76
def get_samples(self, n_token_per_iter: int, force: bool = True):
    cum_seq_len = 0
    samples = []
    while self.cur_idx < len(self._buffer) and cum_seq_len < n_token_per_iter:
        seq_len = self._buffer_sample_lens[self.cur_idx]
        if self.cur_idx not in self.del_idxs and (
            (force is True and cum_seq_len == 0) or (seq_len <= n_token_per_iter - cum_seq_len)
        ):
            cum_seq_len += seq_len
            samples.append(self._buffer[self.cur_idx])
            self.del_idxs.append(self.cur_idx)
        self.cur_idx += 1
    assert len(samples) > 0
    return samples
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dynamic_batching.py#L55-L76)

逐行看，它做的事只有三件：从当前`cur_idx`向后顺序扫描；如果一个样本能塞进剩余预算就选它；如果这是本次的第一个样本（`cum_seq_len == 0`且`force=True`），即使它单独超过预算也选。扫描到`cum_seq_len >= n_token_per_iter`就停，剩下没选中的样本留在buffer里等下一轮。`get_micro_batch`随后调用`flush()`，把已选索引对应的元素从`_buffer`和长度表里删掉，并把`all_token_cnt`减去已选长度；这里没有排序，也没有best-fit重排，时间复杂度是O(buffer_size)。

`force`这个条件值得单独说。它保证了每个micro-batch至少有一个样本，不会因为预算太小而死循环，但副作用是**token budget只是软上限**。当某条样本的有效长度超过当前预算时，这个样本会独占一个micro-batch，并让实际token数超过预算。我用CPU模拟复算过两类分布（`codes/packing_sim.py`）：预算8192、长度范围`[256, 2048]`时，200与500的buffer下fill ratio都是98.7%，没有超预算batch；把长度范围放宽到`[128, 8192]`、预算压到4096后，4635个batch里有2999个超过预算，平均每个batch 5323个token，fill ratio到了130%。这组CPU模拟揭示了一个真实边界：**当"单样本长度可能超过token预算"时，动态batching保证的是前进，不是显存上界。** 常规配置里`max_seq_len`会截断样本，预算通常又等于`micro_batch_size × max_seq_len`，所以超预算主要出现在warmup的早期或长度异常的数据上。

### 2.3 何时算"满了"，以及warmup的尺度

`TextBatchingStrategy.is_ready_for_micro_batch`用两个条件判断buffer是否可出batch：样本数不少于`buffer_size`，且总token数不少于`token_micro_bsz`。`put_item`会丢掉只有1个token的空串样本，避免它们污染打包。warmup则是一个线性公式：

```python
# veomni/data/dynamic_batching.py:152-183
def is_ready_for_micro_batch(self) -> bool:
    return len(self.buffer) >= self.buffer_size and self.buffer.all_token_cnt >= self.token_micro_bsz

def put_item(self, item: Dict[str, Any]):
    if item["input_ids"].shape[-1] <= 1:
        print("WARNING: EMPTY STRING.")
        return
    self.buffer.append(item)

def get_cur_token_micro_bsz(self):
    warmup = self.bsz_warmup_steps > 0 and self._step <= self.bsz_warmup_steps
    if warmup:
        return (
            self.token_micro_bsz - self.bsz_warmup_init_mbtoken
        ) * self._step // self.bsz_warmup_steps + self.bsz_warmup_init_mbtoken
    else:
        return self.token_micro_bsz

def get_micro_batch(self, step) -> Any:
    self._step = step
    cur_token_micro_bsz = self.get_cur_token_micro_bsz()
    samples = self.buffer.get_samples(cur_token_micro_bsz)
    self.buffer.flush()  # remove the selected samples.
    return samples
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dynamic_batching.py#L152-L183)

按`get_cur_token_micro_bsz`的整数除法，若`token_micro_bsz=8192`、`bsz_warmup_init_mbtoken=200`、`bsz_warmup_steps=100`，第0、10、25、50、75、100步的预算分别是200、999、2198、4196、6194、8192。这个表由`codes/packing_sim.py`复算过，与公式一致。

warmup的设计意图是让训练早期的batch小一些，避开allocator还没热起来时的显存尖峰；但结合2.2的`force`条件，早期预算200对长度超过200的常见样本偏小，所以实际效果更接近"每条样本单独成一个micro-batch"，而不是"严格200个token"。

### 2.4 checkpoint与resume：动态的是dataloader状态

动态batching不改变模型参数形状，所以DCP的model/optimizer state与长度均衡无关；真正被长度影响的是"当前buffer里还剩哪些样本"。`DynamicBatchSizeDataLoader.state_dict`会复制公开字段并附带底层dataloader状态；如果strategy有`state_dict`也会一并保存。但`TextBatchingStrategy`没有实现`state_dict`，`DynBszBuffer`顶部还留着`# TODO: add state dict for buffer to resume training.`（[dynamic_batching.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dynamic_batching.py#L28)）。因此主进程路径resume时保留的是`step`与底层iterator状态，buffer里未消费的样本不会被精确恢复。

worker路径的`DynamicBatchingSizeDataset`补上了这块：`state_dict`保存`buffer`（全量样本或`save_by_idx`的索引）、`buffer_token_count`与上游dataset状态，`load_state_dict`会重建buffer并断言token计数一致；`save_by_idx=True`时还需要dataset支持`get_item` / `output_index_for_resume`（[dataset.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dataset.py#L724-L752)、[dataset.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dataset.py#L980-L1075)）。需要注意一个行为差异：worker路径文档注释明确标注`force_generate_long_sequence`暂未支持（[dataset.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/dataset.py#L749-L751)），与主进程`DynBszBuffer`默认`force=True`放行单条超预算样本不同。这条路径是当前源码里唯一能精确恢复动态batching中间状态的实现；如果任务要求resume后数据序列完全一致，应把`dyn_bsz_runtime`设为`worker`并评估`dyn_bsz_dataset_save_by_idx`的开销。

checkpoint回调把dataloader状态放进`extra_state`（[checkpoint_callback.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/trainer/callbacks/checkpoint_callback.py#L111-L123)）；DCP侧另有EP+FSDP的"extra parallel dim" drop/restore逻辑，负责让2D DTensor与DCP的reshard规则对上（[dcp_checkpointer.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/checkpoint/dcp_checkpointer.py#L295-L320)）。这部分与序列长度无关，属于并行维度的checkpoint兼容，按需了解即可。

## 3. packing与SP切分：长度如何变成`cu_seqlens`

动态batching选出来的是一组样本dict，真正把它们拼成模型输入的是`MainCollator`。当前主线的collator是一根流水线：`PrecomputePositionIDsCollator`补`position_ids`，`PackingCollator`沿序列维拼接并生成`cu_seqlens`，如果启用了SP，再追加一个`SequenceParallelCollator`做pad和slice（[data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L392-L460)）。

`PackingCollator`做三件与长度强相关的事：把`labels`中第2个起每个样本（`i >= 1`）的第一个token标成`IGNORE_INDEX`（`for i in range(1, len(batch[key]))`，[data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L258-L260)），这样拼接处不会把上一个样本的预测算进loss（第1个样本的首token会在后续label左移时自然丢弃）；把`input_ids`、`labels`、`position_ids`等沿`pack_dim`拼起来；未启用SP时，它在这里调用`add_flash_attention_kwargs_from_position_ids`生成`cu_seq_lens_q/k`和`max_length_q/k`，启用SP时这一步会推迟到`SequenceParallelCollator`里做（[data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L237-L278)）。这也解释了为什么`attention_mask`在VeOmni里被刻意保持全1：`create_causal_mask`会按`input_ids`长度反切`attention_mask`，而varlen的边界信息已经交给`position_ids`和`cu_seqlens`了（[data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L429-L435)）。

SP打开后，`SequenceParallelCollator`会再改写一次长度。它的关键步骤是：先把`labels`左移一位并在尾部补`IGNORE_INDEX`；对需要pad的字段向上补齐到`sp_size × pad_scale`的整数倍；对`sp_slice=True`的字段按`sp_rank`用`narrow`切片；最后基于补齐后的`position_ids`计算flash-attention的`cu_seqlens`，并把`position_ids`也切到本rank（[data_collator.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L336-L379)）。下面是最能说明"长度如何被SP改写"的片段：

```python
# veomni/data/data_collator.py:336-379
if not self.seq_classification:
    # shift labels
    labels = batch["labels"][..., 1:].contiguous()
    labels = F.pad(labels, (0, 1), "constant", IGNORE_INDEX)
    batch["labels"] = labels

# ... 对每个 key 做 sp_padding / sp_slice ...

add_flash_attention_kwargs_from_position_ids(batch)

batch["position_ids"] = self.sp_slice(
    "position_ids", batch["position_ids"], dim=self.collate_infos["position_ids"].pack_dim
)
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/data/data_collator.py#L336-L379)

把2.2节的`DynBszBuffer`打包与本节的两级collator串起来，数据层的完整张量布局变换如下图所示：

<div align="center">
  <img src="./pics/dyn-bsz-buffer-packing.svg" alt="VeOmni数据层从DynBszBuffer贪心打包到PackingCollator拼接与SequenceParallelCollator补齐切分的张量变换图" width="100%">
</div>

这里的顺序很关键：`cu_seqlens`是在SP pad之后、`position_ids`切片之前，用补齐后的完整`position_ids`算出来的；`labels`的shift也发生在SP之前。对长度均衡来说，这意味着SP的padding不会以"多出来的样本"进入loss，因为pad位置的label被设成了`IGNORE_INDEX`；但在attention侧，补出来的token仍会占据`cu_seqlens`尾部的一段，成为一次额外的"短序列"。padding的量级由`sp_size`决定：`seq_len=1002, sp=4`时补到1004（多2个token，0.2%）；`8193, sp=8`时补到8200（多7个token，0.1%）。这组数字由`codes/packing_sim.py`按`sp_chunk_size = ceil(seq_len/sp)`直接算得，反映了尾部补齐的理论占比量级。

另一点是每个DP rank的buffer是独立的。`StatefulDistributedSampler`按`dp_size`切数据，动态batching在本地组batch，没有跨rank的长度同步。所以同一个optimizer step里，rank 0的有效token数可能明显多于rank 7；这个差异不会自动消失，它会被带到loss和梯度聚合里，这正是下一节要处理的事。

## 4. Ulysses：花一次all-to-all把序列换成头

把每个rank的序列切短之后，attention仍然需要看到完整序列。Ulysses的做法是在注意力计算前后各做一次all-to-all：输入是"局部序列 × 全部头"，交换后变成"完整序列 × 局部头"，注意力算完再换回来。这样每张卡只承担`1/sp`的注意力头，在attention之前的投影与FFN中，激活序列维保持`S/sp`；经all-to-all进入attention后变为完整`S`、局部头`H/sp`，代价是每层多出Q/K/V与输出四次集合通信。

当前基线里，Ulysses主要落在`veomni/ops/kernels/attention/__init__.py`的统一`flash_attention_forward`中。模型先通过`OpsImplementationConfig.attn_implementation`选择FA2/FA3/FA4，`__post_init__`在`MODELING_BACKEND=veomni`时把名字改成`veomni_flash_attention_*_with_sp`（[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L832-L858)），随后`apply_veomni_attention_patch`把`flash_attention_forward`注册到Transformers的`ALL_ATTENTION_FUNCTIONS`（[attention/__init__.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/attention/__init__.py#L335-L353)）。下面是Ulysses分支的入口：

```python
# veomni/ops/kernels/attention/__init__.py:242-278
assert q_head_num % ulysses_size == 0, (
    f"num_query_heads ({q_head_num}) must be divisible by ulysses_size ({ulysses_size})"
)
if ulysses_size > kv_head_num:
    assert ulysses_size % kv_head_num == 0, (
        f"ulysses_size ({ulysses_size}) must be divisible by num_key_value_heads ({kv_head_num})"
    )
    n_repeat = ulysses_size // kv_head_num
    key = torch.repeat_interleave(key, dim=2, repeats=n_repeat)
    value = torch.repeat_interleave(value, dim=2, repeats=n_repeat)

if query.ndim == 4 and query.size(0) == 1:
    query, key, value = query.squeeze(0), key.squeeze(0), value.squeeze(0)
    query = gather_seq_scatter_heads(query, seq_dim=0, head_dim=1, group=ulysses_group, unpadded_dim_size=unpadded_seq_len)
    # key / value 同理
else:
    query = gather_seq_scatter_heads(query, seq_dim=1, head_dim=2, group=ulysses_group, unpadded_dim_size=unpadded_seq_len)
    # key / value 同理
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/attention/__init__.py#L242-L278)

这段代码交代了三个约束。第一，`q_head_num`必须能被`ulysses_size`整除，这是Ulysses的硬条件；GQA模型里如果`ulysses_size > kv_head_num`，会先把K/V的头`repeat_interleave`到`ulysses_size`份，反向时再对重复的头求和。第二，代码区分了4D且batch=1的varlen布局和普通4D布局，分别用`seq_dim=0/head_dim=1`与`seq_dim=1/head_dim=2`做scatter/gather。第三，`unpadded_seq_len`在这里固定传`None`；也就是说，当前attention wrapper里不再做"先pad、all-to-all后再unpad"那次裁剪，padding在collator阶段就已经补齐并被`position_ids`/`cu_seqlens`吸收。

`gather_seq_scatter_heads`本身只是`_SeqAllToAll.apply(group, x, head_dim, seq_dim)`，把"分散头维、聚集序列维"交给底层的`all_to_all_tensor`；`gather_heads_scatter_seq`则反向操作（[ulysses.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/sequence_parallel/ulysses.py#L220-L295)）。底层会根据`scatter_dim/gather_dim`是否都不超过1，选择`_all_to_all_single`或通用的`_all_to_all`；`_SeqAllToAll`在反向时交换`scatter_dim`与`gather_dim`，因此`gather_seq_scatter_heads`在前向"散头聚序列"、在反向"散序列聚头"，两者共用`_SeqAllToAll`（[ulysses.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/sequence_parallel/ulysses.py#L64-L160)）。

通信量可以按元素数估一下。设`B=1, S=8192, D=128`，按MHA（`H_q = H_kv = 32`）和bf16计算，单个Q张量是`8192×32×128×2 = 64 MiB`。在`sp=8`时，每个rank手里是`B×S×H×D/sp = 8 MiB`的Q切片；一次all-to-all中，它要把`(sp-1)/sp`的本地数据发给其他rank，即`64 MiB × 7/64 = 7 MiB`。Q/K/V各一次、输出再一次，前向约`4×7=28 MiB`；反向再做一轮，约28 MiB。也就是说，每层每个rank在`sp=8`下要额外搬约56 MiB的注意力数据，而它手中那块Q切片只有8 MiB。这笔账按张量元素数推导（不含padding与通信重叠），足以说明为什么Ulysses在小序列上不划算：序列越长，`S²`的注意力计算越能盖住这条固定量级的all-to-all。

<div align="center">
  <img src="./pics/ulysses-alltoall-shapes.svg" alt="VeOmni Ulysses序列并行单层Attention前反向4D张量维度交换、GQA头数约束与MHA通信量估算图" width="100%">
</div>

异步模式把QKV投影和all-to-all叠起来。`AsyncUlyssesQKVProjection`先算Q投影并立刻发起Q的异步all-to-all，再在通信进行时算K投影、发起K的all-to-all，最后处理V和QK norm（[async_ulysses.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/sequence_parallel/async_ulysses.py#L48-L120)）。当前代码里这条异步路径只服务于Qwen3-VL的patch配置和Wan的DiT路径，通用FlashAttention wrapper走的是同步的`flash_attention_forward`。

在Ulysses与FSDP的协同上，`ParallelState`的条件性mesh维度是`[pp, dp_replicate, dp_shard, ulysses, cp, tp]`，当`ulysses_size > 1`时`dp_shard_sp`会同时包含`dp_shard`与`ulysses`（[parallel_state.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/parallel_state.py#L485-L588)）；`fsdp_mesh`在SP打开时直接取`dp_shard_sp`，`fsdp_size = world_size / (pp_size × tp_size)`（[parallel_state.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/parallel_state.py#L250-L276)）。当前默认把SP维纳入FSDP分片（`include_sp_in_fsdp=True`），设为`False`会直接抛出"Decoupled sequence parallel has not been implemented"。

## 5. loss归一化：让每个token的梯度权重与rank无关

因为每个rank的动态batching独立决定micro-batch，同一step里各rank的有效token数可以不同。假如rank 0有4000个有效token、rank 1有8000个，而两边都算一个"按本rank平均值"的loss，再做梯度平均，那么rank 0的每个token实际获得的梯度权重会是rank 1的两倍。VeOmni用两层机制修正这件事。

第一层在SP组内，是`ReduceLoss`：它先把当前rank的mean loss乘回`num_valid_tokens`变成sum，在unified SP group上all-reduce loss与有效token数，再除以该SP组内的总有效token数；反向时乘以`sp_size × local_tokens / sp_group_tokens`，并给SP组内总有效token数为0的情况加了`clamp_min(1)`保护，避免0/0的NaN沿着FSDP传播（源码中该分母变量名为`global_num_tokens`，实际归约范围是SP组，见[loss.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/sequence_parallel/loss.py#L27-L60)）。

第二层在trainer侧，是`mean_global_loss`。它遍历每个loss key，先把当前micro-batch的有效token数在SP组内求和，再把整个global batch的有效token数在全局DP×SP所有rank上all-reduce，然后按`cur_loss × cur_token_len / all_reduced_len × fsdp_size`缩放；如果启用了SP，再除以`sp_size`（[loss_utils.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/utils/loss_utils.py#L54-L89)）。trainer在`postforward`里调用它（[trainer/base.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/trainer/base.py#L537-L545)），而`micro_batch_token_len`与`micro_batches_token_len`由`count_loss_token`从`labels != IGNORE_INDEX`数出来。下面这段浓缩了核心缩放：

```python
# veomni/utils/loss_utils.py:71-88
cur_token_len = micro_batch_token_len[f"{loss_name}_tokens"]
if get_parallel_state().sp_enabled:
    cur_token_len = all_reduce(cur_token_len.item(), op="sum", group=get_parallel_state().sp_group)

all_reduced_len = all_reduce((micro_batches_token_len[f"{loss_name}_tokens"].item()), op="sum")

if all_reduced_len != 0:
    cur_loss = cur_loss * cur_token_len / all_reduced_len * get_parallel_state().fsdp_size
else:
    if not torch.allclose(cur_loss, torch.zeros_like(cur_loss)):
        raise ValueError(...)

if get_parallel_state().sp_enabled:
    cur_loss = cur_loss / get_parallel_state().sp_size

loss_dict[key] = cur_loss
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/utils/loss_utils.py#L71-L88)

这里的`fsdp_size`乘法和`sp_size`除法是同一笔账的两面：FSDP默认会按它的world size平均梯度，所以要乘回来；而SP组的梯度已经被FSDP一起平均过，再除一次才能回到"按全局有效token加权"。换句话说，**动态batching把"一个step里每个micro-batch的token数"变成了变量，loss侧就必须用token数做权重，而不能用micro-batch数或rank数做权重。** 做到这里，长度不均衡在数据和梯度两条线上才算闭环。

## 6. Group GEMM：把每个专家多少token交给cumsum

MoE层里的长度问题和前面一脉相承：路由后，每个token会选中top-k个专家，于是每个专家拿到的token数`m_i`各不相同。最直接的实现是对每个专家单独调一次`matmul`，但专家数一多，kernel launch的次数和每个GEMM的M维都很难看。Group GEMM的做法是先把token按专家排序、拼成一个连续张量，再让一个kernel用`cumsum`知道每个专家的偏移，在同一个grid里把所有专家的GEMM算完。

先看非EP路径的前向。`TritonFusedMoeExpertFunction.forward`用`expert_histogram`统计每个专家的token数，用`argsort`两次构造`scatter_index`，再用`moe_scatter`把token按专家聚到一起，然后对`cumsum(splits)`调三次`group_gemm_same_nk`（[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/group_gemm.py#L23-L105)）：

```python
# veomni/ops/kernels/moe/group_gemm.py:39-60
splits = expert_histogram(expert_index, num_experts)
scatter_index = expert_index.flatten().argsort(stable=True).argsort().int().view(expert_index.shape)
scatter_output = moe_scatter(hidden_states, scatter_index)

cumsum_t = torch.cumsum(splits, dim=0)
fc1_1_output = group_gemm_same_nk(
    a=scatter_output,
    b=fc1_1_weight,
    cumsum_M=cumsum_t,
    max_M=scatter_output.shape[0],
    transpose_a=False,
    transpose_b=True,
)
# fc1_2_output 同理，随后 silu(fc1_1) * fc1_2，再过 fc2
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/group_gemm.py#L39-L60)

这里有一个很容易被误读的点：`max_M`在调用处传的是`scatter_output.shape[0]`，也就是所有专家的token总数，而不是"单个专家的最大token数"。kernel用`max_M`决定grid的M维上界，再用`cumsum_M`读出当前group的`gtid_start/gtid_end`，当`m * BLOCK_M >= m_size`时直接`return`（[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/_kernels/kernel/group_gemm.py#L91-L98)）。也就是说，grid的规模按总量铺开，每个专家只在前`ceil(m_i/BLOCK_M)`个M tile上真正干活，其余tile直接提前返回。虽然参数名叫`max_M`，但调用方传入的是总token数；这个参数在代码里起到"M维上界"的作用，而`cumsum_M`才是每个专家真实长度的来源。

kernel本体由几个装饰器和一个`tl.dot`循环构成：`@pretuned`根据`total_M`、`N`、`K`和是否转置生成algo key，从同目录的`.bpex`配置加载`BLOCK_M/N/K`与`GROUP`，找不到就用fallback（默认`BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, GROUP=8`）；`@triton.heuristics`计算`N_ALIGNED`、`K_ALIGNED`、`HAS_ACTIVATION`，决定是否省掉边界谓词；主循环在K维上以`BLOCK_K`步进，调`tl.dot(a, b, c)`累加，支持可选的激活融合与`ACCUMULATE_TO_C`（[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/_kernels/kernel/group_gemm.py#L54-L154)、[pretuned.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/_kernels/utils/pretuned.py#L29-L114)）。反向里的权重梯度用的是`group_gemm_same_mn`：它把分组维换到K维，输出`[G, M, N]`，并在`k == 0`时显式把对应输出清零或跳过，因为不均衡的路由确实会让部分专家分不到token（[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/_kernels/kernel/group_gemm.py#L252-L354)、[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/_kernels/kernel/group_gemm.py#L357-L397)）。

EP路径把这笔长度账从"本地专家"扩展到了"所有rank的本地专家"。`preprocess`先统计本rank每个专家的token数，把每个rank的总token数作为`input_splits`，用一次`all_gather_into_tensor`收集所有rank的各专家计数，再切出本rank负责的本地专家，得到`output_splits`与本地专家的全局token数（[moe_layer.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/moe/moe_layer.py#L30-L69)）：

```python
# veomni/distributed/moe/moe_layer.py:38-69
num_local_tokens_per_expert = expert_mask.sum(dim=(1, 2))
input_splits = num_local_tokens_per_expert.reshape(ep_size, num_local_experts).sum(dim=1).tolist()

num_global_tokens_per_expert = torch.zeros(ep_size, num_local_tokens_per_expert.size(0), ...)
dist.all_gather_into_tensor(num_global_tokens_per_expert, num_local_tokens_per_expert, group=ep_group)

start_idx, end_idx = rank * num_local_experts, (rank + 1) * num_local_experts
num_global_tokens_per_local_expert = num_global_tokens_per_expert[:, start_idx:end_idx].contiguous()
output_splits = num_global_tokens_per_local_expert.sum(dim=1).tolist()
num_global_sum_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=0).to(torch.device("cpu"), non_blocking=True)
```

[源码位置](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/moe/moe_layer.py#L38-L69)

随后`token_pre_all2all`用`input_splits` / `output_splits`做all-to-all，把token送到拥有对应专家的rank并重新按专家排序；`group_gemm_fused_moe_forward`在EP分支里对`num_global_sum_tokens_per_local_expert`求`cumsum`，再按权重形态分派给`EPMergedFc1GroupGemm.apply`（合并的`fc1_1_2_weight`）或`EPGroupGemm.apply`（拆分的`fc1_1_weight`/`fc1_2_weight`）（[group_gemm.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/group_gemm.py#L467-L510)）。`EPGroupGemm.forward`用同一个`cumsum`跑三次`group_gemm_same_nk`，反向再跑dgrad与`group_gemm_same_mn`（[moe_layer.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/distributed/moe/moe_layer.py#L140-L200)）。这里所有splits都是运行时张量，长度不均衡不会被写死到编译期形状里，代价是每层多一次计数all-gather和两次all-to-all。

<div align="center">
  <img src="./pics/group-gemm-token-routing.svg" alt="VeOmni MoE Group GEMM非EP路由重排、Triton 2D Grid按max_M铺开与提前退出以及EP跨卡splits扩展图" width="100%">
</div>

## 7. 算子选择：从环境变量到`OpSlot`与`KernelRegistry`

Group GEMM并不是硬编码进去的，它通过一套算子选择机制被绑定到模型上。算子选择通过`model.ops_implementation.*`完成，不再依赖环境变量开关（`USE_GROUP_GEMM`已不在当前代码中）。`OpsImplementationConfig.moe_implementation`的默认值是`fused_triton`，可选`fused_quack`（SM90+）、`fused_npu`、`eager`；`fused`只作为弃用别名，按硬件解析成`fused_quack`或`fused_npu`并告警（[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L750-L758)、[arguments_types.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/arguments/arguments_types.py#L832-L858)）。

binding发生在`build_foundation_model`。`_bind_veomni_ops`遍历模型模块里的`OpSlot`，对`moe_experts`做一次`removeprefix("fused_")`的名字翻译，然后调用`slot.bind(impl_name)`；非eager的MoE选择还会同步更新`_fused_moe_forward`指针，供生成的modeling代码里的eager-vs-fused guard使用（[auto.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/models/auto.py#L63-L103)）。`OpSlot`本身只是`op_name + variant`的轻量槽位，`bind`时调`KERNEL_REGISTRY.resolve`；`use_non_eager_impl`决定走替换核还是落回原始HF代码（[dispatch.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/dispatch.py#L38-L102)）。

registry侧的注册把`moe_experts/standard`分成`triton`、`quack`、`npu`三个`KernelSpec`，各自带`HardwareRequirement`；`resolve`时若名字不存在抛`KeyError`，硬件不满足抛`RuntimeError`（[moe/__init__.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernels/moe/__init__.py#L148-L199)、[kernel_registry.py](https://github.com/ByteDance-Seed/VeOmni/blob/e25c72f7c31ad7c315ff3a7ac628e75e50d3105f/veomni/ops/kernel_registry.py#L124-L170)）。这条链路上有两份VeOmni仓内设计文档值得对照读：`docs/design/kernel_selection.md`描述的是已落地的配置面与生命周期；`docs/design/unified_kernel_registry.md`标注为Proposal（2026-03-16），里面的实现名、`device_type`字符串和`moe_experts`适配方式与当前代码有差异（例如提案里写的是`triton_group_gemm` / `quack_cutlass`与`device_type="cuda"`，代码里是`triton` / `quack` / `npu`与`device_type="gpu"`，并多了一层`_make_moe_experts_adapter`），正文均以代码实现为准。

这套registry对长度均衡的意义在于：**MoE的"每个专家多少token"是动态的，但"用哪个kernel处理动态形状"必须在构建期确定。** 选择机制把动态性限制在kernel内部（`cumsum_M`、`max_M`、`expert_histogram`），在模型构建时完成硬件与实现名的校验；配置写错会在`OpsImplementationConfig`或`bind`阶段直接报错，不会静默落回eager。

## 8. 三者共同影响吞吐与显存

把前面几条线并起来，长度变量在一个step里流经数据层、并行层、MoE双路径算子层与Loss/FSDP2同步层的全链路如下：

<div align="center">
  <img src="./pics/veomni-length-pipeline.svg" alt="VeOmni长度变量全链路架构图：数据打包、Ulysses序列并行、MoE非EP与EP双路径Group GEMM、Loss归一化与FSDP2同步" width="100%">
</div>

这张图里有三处"长度决定开销"的地方，可以分别记账：

1. **数据层**：动态batching用token预算换掉了固定条数的padding。`codes/packing_sim.py`在`[256, 2048]`均匀分布上的CPU模拟显示，在相同的4096 token预算下，贪心first-fit在`buffer=200`和`buffer=500`时的填充率分别是97.5%和97.7%，同一分布的1000样本离线FFD窗口为99.0%，两者相差1.5与1.3个百分点；将预算提高到8192后，贪心填充率可达98.7%，这组模拟直观支持了在线打包不引入排序重排的工程取舍。
2. **并行层**：padding到`sp_size`的倍数是可控的小开销（示例里0.1%到0.2%），真正固定的是每层Q/K/V/O的四次all-to-all与反向的对称通信；`sp`越大，单卡注意力算力越少、通信占比越高，长序列才能摊平。FSDP把SP维并入`dp_shard_sp`后，参数AllGather与梯度ReduceScatter都要在更大的组上做。
3. **算子层**：Group GEMM用一次kernel launch处理所有专家，代价是grid的上界由`max_M`（调用方传的是总token数）决定，每个专家只在前`ceil(m_i/BLOCK_M)`个M tile上有工作，其余tile直接提前返回；专家越不均，空转tile的比例越高。EP路径还要为每个MoE层做一次计数all-gather和两次all-to-all，splits越不均匀，all-to-all的负载也越不均匀。

主机内存方面，动态batching只额外占用样本缓冲区：每个样本在buffer里存的是`input_ids`、`labels`等tensor的dict，规模随`dyn_bsz_buffer_size`和样本长度线性增长；`dyn_bsz_runtime="worker"`把这个buffer分散到各个worker，主进程只保留batch结果。GPU显存方面，Ulysses把每卡的注意力激活降到`1/sp`，参数仍按`dp_shard_sp`分片；Group GEMM把per-expert的中间张量压成按总token数分配的连续张量，`moe_scatter`的`(T×topk, H)`、`fc1`的`(T×topk, ffn_dim)`等中间量是MoE层的主要激活开销，不均衡时它们的大小由总token数而非最大专家决定。

## 9. 适用范围与总结

本文的结论建立在明确的源码基线与计算口径之上：

- **源码与版本范围**：全文代码分析锁定在VeOmni commit `e25c72f7c31ad7c315ff3a7ac628e75e50d3105f`。其中异步Ulysses当前主要服务于Qwen3-VL与Wan路径，通用FlashAttention路径为同步实现；`docs/design/unified_kernel_registry.md`为设计提案，与实际代码命名存在差异，正文以源码为准。
- **模拟与估算口径**：`codes/packing_sim.py`在CPU上复算动态batching控制流、warmup预算序列与SP padding算术开销；Ulysses的通信字节数与显存分析由张量元素数和公式推导得出（通信账按MHA假设推导），验证范围限定在CPU模拟与公式估算，不含GPU集群实测benchmark。

一句话总结：**在VeOmni里，动态batching决定"一个micro-batch有多少有效token"，packing/SP决定"这些token怎么变成varlen边界与padding"，loss决定"这些token在梯度里算几份"，Ulysses决定"序列怎么在卡间换头"，Group GEMM决定"token怎么按专家聚成动态长度的GEMM"。** 五件事都围绕同一个长度变量；其中任何一环只按静态形状做假设，另一环就要付出额外的padding、通信或空转开销来补齐。

---

### 参考与基线

- 源码基线：`https://github.com/ByteDance-Seed/VeOmni`，commit `e25c72f7c31ad7c315ff3a7ac628e75e50d3105f`（并对照仓内`docs/design/kernel_selection.md`与`docs/design/unified_kernel_registry.md`）。
- 复现脚本：[codes/packing_sim.py](./codes/packing_sim.py)（纯CPU合成序列模拟与公式复算，说明见[codes/README.md](./codes/README.md)）。
- 相邻文章：EP+FSDP的参数与显存见[veomni-ep-fsdp-deep-dive.md](../../rlhf/sys-design/analysis/veomni-ep-fsdp-deep-dive.md)；五框架横评见[training-backend-landscape/readme.md](../../rlhf/training-backend-landscape/readme.md)；FSDP2基础见[torch/fsdp2/readme.md](../fsdp2/readme.md)；MoE token搬运见[torch/deepep/deep-dive.md](../deepep/deep-dive.md)。

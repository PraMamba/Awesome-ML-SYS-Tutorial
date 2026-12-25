# 把多条样本装进一个序列：NeMo AutoModel与Axolotl的sequence packing对照

第一次认真查sequence packing，是因为一批SFT数据里绝大多数样本只有两三百token，而训练配置的`sequence_len`是2048；每步的token槽位看起来排得很满，真正参与loss的却只有一小部分。直觉上把短样本拼起来就行，可一旦动手就会遇到三个问题：拼起来的token里哪些位置属于同一条样本，attention怎么知道不能跨样本看，position id和loss mask又由谁负责重置。更麻烦的是，读两个框架的源码时会发现它们对"packing应该发生在哪一层"的答案完全不同：一个在数据集构建阶段就把样本拼成固定长度的pack，另一个保持单样本数据集，只在BatchSampler里输出嵌套索引。

如果对FSDP/DP的参数切分还不熟，可以先看[FSDP2系统学习教程](../fsdp2/readme.md)；训练框架在并行拓扑、状态分布和checkpoint等维度上的横向比较见[同一个设计问题，五种工程答案](../../rlhf/training-backend-landscape/readme.md)。本篇聚焦packing本身，沿AutoModel与Axolotl的源码回答四个问题：

1. packing改变了哪三份契约：token排布、attention隔离和loss边界；
2. AutoModel为什么先物化pack再转THD，`seq_lens`、`cu_seqlens`、`cu_seqlens_padded`与`position_ids`各自由谁生成；
3. Axolotl为什么把装箱留在BatchSampler，`length`、`position_ids`、带编号的`attention_mask`以及attention patch如何接力；
4. 两种实现为什么不同，代价分别落在数据准备、CPU调度、attention backend还是多rank负载上。

先给出后文会反复引用的源码位置，所有链接均锁定到固定commit与实测行号：

| 框架 | 节点 | 源码位置 | 本文关注点 |
| --- | --- | --- | --- |
| AutoModel | 经典packing算法 | [packed_sequence.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/datasets/llm/packed_sequence.py#L268-L393) | `pack_dataset`、CP补齐、`position_ids`、`seq_lens` |
| AutoModel | 补位与切分 | [packed_sequence.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/datasets/llm/packed_sequence.py#L103-L265) | `_pad_pack`、`_split_and_add_pack` |
| AutoModel | THD collator | [datasets/utils.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/datasets/utils.py#L279-L399) | 堆叠而非拼接、`qkv_format="thd"`、sentinel`-1000` |
| AutoModel | THD转换 | [thd_utils.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/distributed/thd_utils.py#L85-L283) | `cu_seqlens`、`cu_seqlens_padded`、`padding_mask`、`max_seqlen` |
| AutoModel | CP分片 | [context_parallel/utils.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/distributed/context_parallel/utils.py#L675-L875) | `make_cp_batch_for_te`、`thd_get_partitioned_indices` |
| AutoModel | loader与策略 | [loader.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/datasets/loader.py#L192-L267) | `ThdPackingConfig`、`NeatPackingConfig`、pack后再分片 |
| AutoModel | 替代的NEAT路径 | [neat_packing.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/datasets/llm/neat_packing.py#L38-L241) | greedy knapsack、无CP、4D/编号mask collator |
| AutoModel | loss | [masked_ce.py](https://github.com/NVIDIA-NeMo/Automodel/blob/cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6/nemo_automodel/components/loss/masked_ce.py#L21-L89) | `ignore_index=-100`、可选的`mask`、`num_label_tokens` |
| Axolotl | 数据列 | [trainer.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/trainer.py#L92-L128) | `add_position_ids`、`length` |
| Axolotl | 装箱算法 | [multipack.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/samplers/multipack.py#L24-L241) | `ffd_check`、`pack_group`、`pack_parallel`、`allocate_sequentially` |
| Axolotl | BatchSampler | [multipack.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/samplers/multipack.py#L310-L473) | `generate_batches`、跨rank最短长度、效率统计 |
| Axolotl | 嵌套index取样 | [batch_dataset_fetcher.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/data/batch_dataset_fetcher.py#L12-L96) | 自定义`_MapDatasetFetcher`、`remove_multipack_dataloader_patch` |
| Axolotl | collator | [batching.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/collators/batching.py#L128-L196) | 拼接、编号`attention_mask`、`position_ids` |
| Axolotl | 训练参数与collator选择 | [causal.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/builders/causal.py#L270-L300) / [同文件](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/builders/causal.py#L520-L533) | `multipack_real_batches`、`sample_packing_drop_attention_mask`、V2 collator |
| Axolotl | sampler构建与dataloader | [base.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/base.py#L141-L180) / [同文件](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/core/trainers/base.py#L316-L346) | `batch_max_len`、`batch_size`、删`attention_mask` |
| Axolotl | attention隔离 | [utils.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/utils.py#L12-L57) / [multipack.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/monkeypatch/multipack.py#L71-L95) | `get_max_seqlen_in_batch`、`get_unpad_data`、patch条件 |
| Axolotl | attention能力表 | [enums.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/enums.py#L134-L146) | 哪些backend支持varlen packing |
| Axolotl | 校验边界 | [validation.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L186-L203) / [同文件](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/src/axolotl/utils/schemas/validation.py#L1634-L1663) | 无packing backend只告警、CP+packing要求`micro_batch_size=1` |
| Axolotl | 形状证据 | [test_packed_dataset.py](https://github.com/axolotl-ai-cloud/axolotl/blob/c8440999d34f0b4a2c4f4383f4fd84067c9aba44/tests/test_packed_dataset.py#L35-L106) | `micro_batch_size=8`、`sequence_len=1024`时`(1, 8192)` |

## 三份契约：token排布、attention隔离与loss边界

**Sequence packing是把多条长度不一的样本拼进一个固定长度的token窗口，同时保证每条样本在attention与loss上仍被当作独立序列处理。**它首先改变token排布：一条packed样本在张量上就是一个长序列`[A0..Ak, B0..Bm, C0..Cn, pad..]`，不再有batch维上的多个样本；如果只看`input_ids`，模型无法区分`B0`与`A_k`是同一段文本还是两段无关文本。因此第二份契约是attention隔离：**causal mask只阻止一个token看到自己的未来，不会阻止`B0`看到`A`的过去**，所以必须在attention计算里显式引入"同一条样本才互相可见"的约束。第三份契约是loss边界：padding位置不能参与交叉熵，CP补齐的占位token也不能参与，还要防止序列拼接处让上一条样本最后一个token的预测目标落到下一条样本的第一个token上。

把这三份契约放到具体表示上，会看到两种主流做法。**THD（Token-Hidden-Dimension）表示**把batch与sequence两维折叠成一个token维，再用`cu_seqlens`记录每条样本在token流里的起止边界；Transformer Engine等varlen attention kernel直接消费`cu_seqlens`，在每段内做causal attention。**sequence-id表示**则保留二维`[B, S]`张量，但把原本是0/1的`attention_mask`写成样本编号`[1,1,1,2,2,3,3,3,3,0,0]`，或者把`position_ids`在每条样本开头重置为0，让模型或上游代码从编号变化或position跳变里反推出边界。两种做法都不需要构造`[B, 1, S, S]`的显式block-diagonal mask，但二者在元数据生成层、varlen后端支持和context parallel组合方式上各不相同。

下图把"一条样本从数据集到模型"的完整链路按两条泳道对照画出，上方是AutoModel的Dataset物化与THD路线，下方是Axolotl的BatchSampler装箱与`position_ids`路线，底部汇总两者在边界元数据持有者和epoch级重排上的核心权衡：

<div align="center">
  <img src="./pics/packing-pipeline-comparison.svg" alt="NeMo AutoModel数据集物化THD路线与Axolotl BatchSampler动态装箱路线的端到端数据流对比" width="100%">
</div>

**两条路线的核心差别不在"谁更会装箱"，而在装箱结果由谁持有、attention边界在哪一层翻译成kernel元数据。**AutoModel的经典路线把样本永久拼成`packed_dataset`的行，Axolotl则让Dataset保持单样本、每次由sampler动态给出bins；这个选择直接决定了后面所有shape、通信和patch成本。

## 一个可复算的小例子

先用一组长度`[3, 4, 2, 5]`的样本做坐标系。AutoModel的`pack_dataset`在`packed_sequence_size=10`、`cp_size=1`下会产出两个pack；在本地CPU上用[check_packing_geometry.py](./codes/check_packing_geometry.py)调用基线源码运行这个输入，输出为：

```text
input_ids:  [[1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
             [10, 11, 12, 13, 14, 0, 0, 0, 0, 0]]
labels:     [[1, 2, 3, 4, 5, 6, 7, 8, 9, -100],
             [10, 11, 12, 13, 14, -100, -100, -100, -100, -100]]
position_ids: [[0, 1, 2, 0, 1, 2, 3, 0, 1, 2],
               [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
seq_lens:       [[3, 4, 2], [5]]
seq_lens_padded:[[3, 4, 3], [10]]
```

这个输出里有三个值得逐项对账的数字。第一，pack 1装了三条样本，原始长度之和`3+4+2=9`，所以`seq_lens=[3,4,2]`；pack 1距容量还差1个token，这1个pad被加到最后一个样本的`seq_lens_padded`上，写成`[3,4,3]`，于是`seq_lens_padded`之和正好等于`packed_sequence_size`（`3+4+3=10`）。第二，`position_ids`在每条样本开头重置为0，但padding位置并不重新从0开始：pack 1的最后一项是`2`，pack 2的`[5]`被补到长度10后，`position_ids`继续走到`9`。第三，所有pad位置的label都是`-100`，因此交叉熵不会把pad token的预测算进去；`padding_idx=0`只影响`input_ids`，不影响loss。

当`cp_size=2`、`packed_sequence_size=12`、样本长度`[3,5,2,6]`时，CP会把每条样本先补到`2*cp_size=4`的倍数：

```text
pack1: [1,2,3,0 | 4,5,6,7,8,0,0,0]       seq_lens=[3,5]   seq_lens_padded=[4,8]
pack2: [9,10,0,0 | 11,12,13,14,15,16,0,0] seq_lens=[2,6]   seq_lens_padded=[4,8]
```

这里的`0`既是CP补齐token，也是pack尾部补齐token；单看`input_ids`分不出这两种pad，必须同时看`seq_lens`与`seq_lens_padded`。`seq_lens`始终保留原始长度（`[3,5]`、`[2,6]`），`seq_lens_padded`才包含CP补齐与pack补齐（`[4,8]`）。这正是后面`process_input_for_thd`要同时输出真实边界和padded边界的原因。

Axolotl这边不产出packed Dataset的行，而是产出嵌套索引。对长度`[10, 12, 8, 6]`、`bin_capacity=24`、`bin_size=3`，`pack_group`会按输入顺序做first-fit：第一条长度10放入bin 0（剩余14），第二条12放入bin 0（剩余2），第三条8放不进bin 0，于是新开bin 1（剩余16），第四条6放进bin 1（剩余10）。最终bins是`[[0,1],[2,3]]`，接着collator把bin内的样本拼接，`attention_mask`在V2 collator下变成`[1,1,1,2,2,3,3,3,3,0,0]`这种带编号的形态，`position_ids`则每条从0重新开始。它的batch形状由`multipack_real_batches`决定：在Flash类、`multipack_real_batches=False`的常见配置下，`batch_size=1`、`batch_max_len = train_batch_size × sequence_len`；测试`test_packed_dataset.py`里`micro_batch_size=8, sequence_len=1024`得到`(1, 8192)`，而不是`(8, 1024)`。

把上面三组实测数字对应的张量槽位、双边界数组和Axolotl双路边界解析排在一起，差异会更直观：

<div align="center">
  <img src="./pics/tensor-layout-comparison.svg" alt="AutoModel cp_size=1与cp_size=2的THD双边界张量排布与Axolotl Multipack bin布局对照" width="100%">
</div>

## AutoModel：先物化pack，再转THD与CP

### 数据集层：`pack_dataset`的贪心顺序装箱

AutoModel的packing入口不在训练循环里，而在dataloader的配置对象里。`loader.py`定义了`ThdPackingConfig`与`NeatPackingConfig`，默认策略是`thd`；`ThdPackingConfig.build`先按seed打乱dataset（如果支持`shuffle`），可选地并行预tokenize，再调用`pack_dataset`，最后返回`packed_sequence_thd_collater`：

```python
# nemo_automodel/components/datasets/loader.py:219-230
if hasattr(dataset, "shuffle"):
    dataset = dataset.shuffle(seed)
dataset = self._pretokenize(dataset)
dataset = pack_dataset(
    dataset,
    split=split,
    packed_sequence_size=self.packed_sequence_size,
    max_packs=self.max_packs,
    padding_idx=pad_token_id,
    cp_size=cp_size,
)
return dataset, packed_sequence_thd_collater
```

从这段调用链路可以看到两个直接后果：shuffle发生在packing**之前**，由loader负责，而不是`pack_dataset`内部；`ThdPackingConfig`调用`pack_dataset`时没有传`drop_long_samples`，因此使用函数默认值`True`（`packed_sequence.py:274`）。也就是说，超长样本默认被静默跳过，只有在显式传`drop_long_samples=False`时才会因为`seq_len > packed_sequence_size`抛`ValueError`；如果所有样本都被丢掉，函数会抛出`"No packs were produced"`而不是返回空数据集。

`pack_dataset`的主体是一个单遍缓冲循环。每来一条样本，先处理`loss_mask`，再做CP补齐、写入当前pack、检查溢出；溢出时把`previous_sample_boundary`之前的完整样本封成一个pack，并把最后一条"跨过边界"的样本留给下一个pack：

```python
# nemo_automodel/components/datasets/llm/packed_sequence.py:333-367（节选）
# Apply CP padding if needed
if cp_size > 1:
    # Pad sequence to be divisible by 2*cp_size
    cp_padded_len = ((seq_len + cp_divisibility_factor - 1) // cp_divisibility_factor) * cp_divisibility_factor
    cp_padding_amount = cp_padded_len - seq_len

    if cp_padding_amount > 0:
        # Add padding tokens
        input_ids = input_ids + [padding_idx] * cp_padding_amount
        labels = labels + [CROSS_ENTROPY_IGNORE_IDX] * cp_padding_amount

# Update the current pack
# "position_ids" is the pos ids, "seq_lens" is the len of each seq within the pack
current_pack["input_ids"] += input_ids
current_pack["labels"] += labels
# Position IDs should continue for the actual length (including CP padding)
current_pack["position_ids"] += [x % packed_sequence_size for x in range(len(input_ids))]
# Always store original length in seq_lens
current_pack["seq_lens"] += [seq_len]

# If the current pack is over the packed_sequence_size, add it to packs and
# retain any truncated or bumped samples for next pack
while len(current_pack["input_ids"]) > packed_sequence_size and not _should_stop_packing(max_packs, packs):
    current_pack = _split_and_add_pack(
        current_pack,
        packs=packs,
        previous_sample_boundary=previous_sample_boundary,
        packed_sequence_size=packed_sequence_size,
        padding_idx=padding_idx,
        cross_entropy_ignore_idx=CROSS_ENTROPY_IGNORE_IDX,
        cp_size=cp_size,
    )

# Keep track of previous sample boundary
previous_sample_boundary = len(current_pack["input_ids"])
```

逐段看：`cp_size > 1`时每条样本先补到`2*cp_size`的倍数，补齐位置在`input_ids`里填`padding_idx`、在`labels`里填`-100`；`seq_len`在补齐之前就存进`seq_lens`，所以`seq_lens`始终是原始长度。`position_ids`用`range(len(input_ids))`生成，这里的`len(input_ids)`是**包含CP补齐后的长度**，所以CP补齐token也拿到连续的位置，下一条样本再从0开始；`% packed_sequence_size`用于防止单条样本与pack等长时越界。`previous_sample_boundary`记录的是"上一条完整样本结束的位置"，而不是当前pack的长度；溢出时`_split_and_add_pack`按这个边界切出完整的pack，并把跨边界的最后一条样本原样带到下一个pack，避免把一条样本从中间截断。`_split_and_add_pack`的`seq_lens`处理是`current_pack["seq_lens"][:-1]`保留已封pack的样本，`[-1]`作为下个pack的`seq_lens`（`packed_sequence.py:222-265`）。

补位与`seq_lens_padded`的计算在`_pad_pack`里（`packed_sequence.py:103-176`）。它先按`packed_sequence_size - len(input_ids)`计算`num_padding_tokens`，把tokens补到`padding_idx`、labels补到`-100`；把原`seq_lens`克隆为`original_seq_lens`；再根据`cp_size`计算每条序列的padded长度，并把pack级padding加到最后一个序列上。`position_ids`的补位部分则从上一条的最后一个位置继续`arange`，并clamp到`packed_sequence_size - 1`，因此pack 2的`position_ids`会走到9，而不是重新从0开始。这里的设计取舍是：样本内部的position reset由采样顺序保证，pack尾部padding已由`labels=-100`和`cu_seqlens`屏蔽，其position值不进入有效attention或loss，继续递增只是避免重复从0编号。

`pack_dataset`的复杂度是单次遍历`O(n)`，不排序、不做bin packing，因此它保留样本在shuffle后的相对顺序，pack的填充率完全取决于相邻样本长度分布。当前实现还支持在packing前用`tokenize_dataset_parallel`并行tokenize（`packed_sequence.py:44-90`），但那是数据准备的加速，不改变装箱顺序；`max_packs`会提前停止遍历，而`drop_long_samples`与`loss_mask`在进入缓冲前处理。

### collator：保留batch维，等下游再展平

`packed_sequence_thd_collater`对每个pack做`torch.stack`，保留batch维。这样做的一个重要原因是pipeline parallelism：PP需要在batch维切microbatch，如果collator当场把batch展平成`[total_tokens]`，PP就没法按样本切。对缺少`seq_lens`的普通样本（例如ChatDataset），这个collator会合成单序列pack：把每条样本的`seq_lens`设为`[actual_len]`、`seq_lens_padded`设为`[max_len]`、`position_ids`设为`range(max_len)`，并把labels补到`-100`，从而让THD路径也可以处理未预pack的数据：

```python
# nemo_automodel/components/datasets/utils.py:385-399
tokens = batchify(torch.stack([torch.tensor(x["input_ids"]) for x in batch]))
labels = batchify(torch.stack([torch.tensor(x["labels"]) for x in batch]))
position_ids = batchify(torch.stack([torch.tensor(x["position_ids"]) for x in batch]))

seq_lens = batchify(torch.LongTensor(pad_within_micro([x["seq_lens"] for x in batch], -1000)))
seq_lens_padded = batchify(torch.LongTensor(pad_within_micro([x["seq_lens_padded"] for x in batch], -1000)))

return {
    "input_ids": tokens,
    "labels": labels,
    "position_ids": position_ids,
    "seq_lens": seq_lens,
    "seq_lens_padded": seq_lens_padded,
    "qkv_format": "thd",
}
```

`seq_lens`与`seq_lens_padded`是变长列表，不同pack里的样本数可能不同，所以`pad_within_micro`用哨兵`-1000`把它们补成矩形`[B, max_num_packs]`；下游`process_input_for_thd`会过滤掉等于`-1000`的项。`qkv_format="thd"`是这条路径的显式标记，后续CP与模型forward都会据此选择THD分支。这个collator的输出里**没有`attention_mask`**，也没有`[B, 1, S, S]`的block-diagonal mask；attention隔离依赖下一步生成的`cu_seqlens`以及模型/TE对`seq_lens`的消费。`create_block_causal_mask`函数仍保留在`packed_sequence.py:396-437`，但仅作为辅助工具存在，THD主路径不会在collator里构造4D mask。

### `process_input_for_thd`：真实边界与padded边界分开

collator之后，训练循环把BSHD转成THD。`process_input_for_thd`先把batch维和序列维flatten成`total_tokens`，然后从`seq_lens`算`cu_seqlens`、从`seq_lens_padded`算`cu_seqlens_padded`：

```python
# nemo_automodel/components/distributed/thd_utils.py:204-248（节选）
if seq_lens is not None:
    seq_lens_flat = seq_lens.reshape(-1)
    valid_seq_lens = seq_lens_flat[seq_lens_flat != seq_lens_padding_value]

    cu_seqlens = torch.cat(
        [
            torch.tensor([0], dtype=valid_seq_lens.dtype, device=valid_seq_lens.device),
            torch.cumsum(valid_seq_lens, dim=0),
        ]
    )
    cu_seqlens = cu_seqlens.to(dtype=torch.int32).to(device=valid_seq_lens.device)

    if seq_lens_padded is not None:
        seq_lens_padded_flat = seq_lens_padded.reshape(-1)
        valid_seq_lens_padded = seq_lens_padded_flat[seq_lens_padded_flat != seq_lens_padding_value]

        cu_seqlens_padded = torch.cat(
            [torch.tensor([0], device=valid_seq_lens_padded.device), torch.cumsum(valid_seq_lens_padded, dim=0)]
        )
        cu_seqlens_padded = cu_seqlens_padded.to(dtype=torch.int32).to(device=valid_seq_lens_padded.device)

    # Trailing-only pack-pad (cp_size==1): absorb into cu_seqlens[-1] so
    # the emit gate below drops cu_seqlens_padded and TE skips its
    # pad_between_seqs=True path. CP>1 differs in multiple entries and
    # falls through; both arrays are emitted and TE handles padding.
    if (
        cu_seqlens is not None
        and cu_seqlens_padded is not None
        and cu_seqlens.numel() == cu_seqlens_padded.numel()
        and cu_seqlens.numel() > 1
        and torch.equal(cu_seqlens[:-1], cu_seqlens_padded[:-1])
    ):
        _total = int(total_tokens)
        _real_total = int(cu_seqlens[-1].item())
        if _real_total < _total:
            _extended = cu_seqlens.clone()
            _extended[-1] = _total
            cu_seqlens = _extended
            cu_seqlens_padded = cu_seqlens.clone()

    # Compute max_seqlen from the FINAL cu_seqlens to honor TE's contract
    # (``max_seqlen_q >= max(cu_seqlens[i+1] - cu_seqlens[i])``, see TE's
    # cpp_extensions/fused_attn.py:152-159).
    if cu_seqlens is not None and cu_seqlens.numel() > 1:
        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().to(dtype=torch.int32)
```

`process_input_for_thd`把真实边界与padded边界分开维护：它先由`seq_lens`（真实长度）算`cu_seqlens`，再由`seq_lens_padded`单独算`cu_seqlens_padded`。当`cp_size==1`、只有pack尾部padding时，`cu_seqlens[:-1]`与`cu_seqlens_padded[:-1]`相同，代码把尾部pad吸收进`cu_seqlens[-1]`，使`cu_seqlens[-1] == total_tokens`，并在返回时因两者相等而省略`cu_seqlens_padded`，让TE走不带`pad_between_seqs`的快路径。当`cp_size>1`、序列之间存在CP补齐时，两者的中间边界不同，`cu_seqlens_padded`会被保留并作为`cu_seqlens_q_padded/kv_padded`传给TE。对应前面两个实测例子：`cp_size=1`下`seq_lens=[3,4,2]`输出`cu_seqlens=[0,3,7,10]`（尾部1个pad被吸收）、不发`cu_seqlens_padded`；`cp_size=2`下`[3,5,2,6]`输出`cu_seqlens=[0,3,8,10,16]`、`cu_seqlens_padded=[0,4,12,16,24]`、`max_seqlen=6`。如果只用`seq_lens_padded`做cumsum，会直接丢掉真实序列长度与CP补齐槽位的区别。

`padding_mask`优先由pack布局推导（`_thd_padding_mask`，`thd_utils.py:48-82`）：每条序列占`[start_i, start_i + padded_i)`，其中前`real_i`个是真实token，其余是padding，遍历所有序列后把尾部pack pad也标为True。只有调用方完全没有提供`seq_lens`时，才回退到`thd_padding_mask_from_token_ids`，而这个fallback会检查pad id是否也作为内容出现，若出现就抛`ValueError`（`thd_utils.py:18-45`）。这种按布局推导的设计避免了一个常见边界错误：当`pad_token_id`恰好等于`<|endoftext|>`这类内容token时，按token值比较会把真实token误判成pad，按布局推导则不会。在前面的`cp_size=2`实测输出里，即使CP补齐位置的token值都是0，`padding_mask`也能准确标为True。

### CP：把token流按`thd_get_partitioned_indices`切开

AutoModel的packing与context parallel是同一套设计的一部分。`cp_size>1`时`pack_dataset`把每条序列补到`2*cp_size`的倍数，然后在训练时`make_cp_batch_for_te`先调用`split_batch_into_thd_chunks`（内部仍是`process_input_for_thd`），再由`_shard_thd_chunk_for_te`按CP rank切token：

```python
# nemo_automodel/components/distributed/context_parallel/utils.py:829-862（节选）
cp_size = cp_mesh.size()
cp_rank = torch.distributed.get_rank(group=cp_mesh.get_group()) if cp_mesh is not None else 0

local_indices = tex.thd_get_partitioned_indices(
    filtered_cu_seqlens_padded, batch["input_ids"].size(0), cp_size, cp_rank
)
mask_keys = ["input_ids", "labels", "position_ids", "padding_mask"]
for key in mask_keys:
    if key in batch:
        batch[key] = batch[key].index_select(0, local_indices)

output_batch = batch.copy()
output_batch.pop("attention_mask", None)
output_batch.pop("cu_seqlens_padded", None)

max_seqlen = (filtered_cu_seqlens_padded[1:] - filtered_cu_seqlens_padded[:-1]).max().item()
output_batch.update(
    {
        "input_ids": batch["input_ids"].to(torch.int64).contiguous(),
        "labels": batch["labels"].to(torch.int64).contiguous(),
        "position_ids": batch["position_ids"].to(torch.int64).contiguous(),
        "cu_seqlens": cu_seqlens_padded.to(torch.int32).contiguous(),
        "max_seqlen": torch.tensor(max_seqlen).to(torch.int32).to(device=cu_seqlens_padded.device),
        "qkv_format": qkv_format,
        "cp_size": cp_size,
        "cp_rank": cp_rank,
    }
)
```

这段逻辑里有五个关键细节。第一，函数通过`import transformer_engine_torch as tex`直接调用`tex.thd_get_partitioned_indices`。第二，传入分区函数的是`filtered_cu_seqlens_padded`而不是真实的`cu_seqlens`：zigzag CP把每条序列切成`2*cp_size`段，每个rank拿首尾对称的两段（合计`padded_len/cp_size`个token），因此`pack_dataset`在打包阶段必须先把每条序列补到`2*cp_size`的倍数（`packed_sequence.py:311,334-336`）。第三，切完token之后，`output_batch`弹出`cu_seqlens_padded`键，同时把`output_batch["cu_seqlens"]`设为整包未切分的`cu_seqlens_padded`，`max_seqlen`也由整包的`filtered_cu_seqlens_padded`算得（`context_parallel/utils.py:851,857`），再配合`cp_size`与`cp_rank`一起传给TE，由TE的CP attention kernel在内部换算各rank区间。第四，`input_ids`、`labels`、`position_ids`、`padding_mask`共用同一个`local_indices`做`index_select`，保证token对齐的四个张量不会错位；`position_ids`在切之前已经按样本重置好，切之后每个rank拿到的是自己那段token的原始位置值，不会再重新编号。第五，CP补齐位置的labels已经是`-100`，所以即使它们被分到某个rank，也不会贡献loss。

CP与packing的边界条件在`train_ft.py`里还有一道检查：如果`cp_size>1`且开启了packed sequence，而模型的`supports_cp_with_sequence_packing`为假，就抛错并提示关闭packing或切到TE attention（`train_ft.py:692-706`）。另外`process_input_for_thd`支持`position_ids`的3D mRoPE布局（`[n_rope, batch, seq]`折叠成`[n_rope, 1, total_tokens]`），但`split_batch_into_thd_chunks`的注释明确说明多chunk的mRoPE路径尚未验证，实际使用多模态+CP/PP+packing时需要单独核对。

### 每个rank的负载与loss边界

AutoModel的packed Dataset在dataloader构建阶段物化：`DataloaderConfig.build`先`_build_dataset`，再调用`packing.build`，最后用`StatefulDistributedSampler`按`(dp_rank, dp_world_size)`分片（`loader.py:659-671`与`loader.py:500-502`）。这意味着packing本身在每个rank上都会执行一遍（相同seed得到相同pack行），随后sampler让每个DP rank只拿自己的那部分pack（`drop_last=True`）；TP/PP/CP维度的rank在同一个DP组内共享同一批pack，CP再按token切。保存或加载dataloader状态时，sampler的位置由`StatefulDataLoader`负责，packing的结果不会作为单独状态落盘：只要恢复时dataset与seed一致，packed Dataset就能重建，但若中途修改了数据或packing配置，pack行号就不再对应。

Loss边界由labels的`-100`承担。`_pad_pack`把pack尾部padding的labels设为`-100`，`pack_dataset`的CP补齐也把labels设为`-100`，`MaskedCrossEntropy`默认`ignore_index=-100`，最终`F.cross_entropy`会忽略这些位置（`masked_ce.py:21-89`）。在PP+THD下，`train_ft.py`还会把`cu_seqlens`传给pipeline schedule上的loss函数（当模型没有输出per-microbatch seq_idx尾信息时作为fallback），用来遮住跨序列边界（`train_ft.py:1105-1114`）；这属于PP loss的额外处理，不是普通单卡路径的必要条件。`padding_mask`则不是loss的输入，它主要供MoE路由、CP sharder或模型内部的padding处理使用，其权威来源是pack布局而非token值。还有一点：`pack_dataset`在`loss_mask`存在时会把`mask == 0`的label写成`-100`（`packed_sequence.py:96-100`、`315-316`），所以"哪些token参与loss"在进入tensor前就已经编码进labels，后续loss函数不需要知道样本边界。

### 另一条合法路径：NEAT的greedy knapsack

AutoModel除经典`thd`策略外，还在`loader.py`的`_PACKING_CONFIGS`中注册了`neat`策略。当`packed_sequence.packing_strategy`为`neat`时，`NeatPackingConfig.build`调用`neat_pack_dataset`和`neat_packed_collater`。`neat_pack_dataset`先把所有样本读入内存，用`greedy_knapsack`按长度降序、每次放进当前最不满且能容纳的bin（最小堆实现）：

```python
# nemo_automodel/components/datasets/llm/neat_packing.py:52-77（节选）
N = len(lengths)
# Sort indices by descending length for better packing
sorted_indices = sorted(range(N), key=lambda i: -lengths[i])

# Min-heap of (current_fill, bin_index)
heap: list[tuple[int, int]] = []
bins: list[list[int]] = []

for count, idx in enumerate(sorted_indices):
    length = lengths[idx]
    if length > max_length:
        continue  # handled by caller (drop or raise)

    # Min-heap: the least-filled bin is at the top.
    # If even that bin can't fit the sample, no bin can — open a new one.
    if heap and heap[0][0] + length <= max_length:
        fill, bin_idx = heapq.heappop(heap)
        bins[bin_idx].append(idx)
        heapq.heappush(heap, (fill + length, bin_idx))
    else:
        new_bin_idx = len(bins)
        bins.append([idx])
        heapq.heappush(heap, (length, new_bin_idx))
```

这条路径和`thd`的关键差别是：`NeatPackingConfig.build`明确丢弃`cp_size`与`supports_seq_lens`（`loader.py:251`），不参与CP的THD流程；`neat_packed_collater`会给每个pack返回`attention_mask`，对Flash Attention保留`[B, S]`的编号mask，对`sdpa/eager`调`_indexed_mask_to_4d_block_causal`转成`[B,1,S,S]`布尔mask（`datasets/utils.py:471-543`）。换句话说，AutoModel的经典`thd`路径用`seq_lens`/`cu_seqlens`把边界交给TE，而NEAT路径回到"编号mask或显式block mask"的通用表示，以更高的装箱自由度换取通用attention支持，但放弃了CP与TE的THD原生链路。

## Axolotl：在BatchSampler里装箱，把边界交给`position_ids`

### 数据准备：先写`length`与`position_ids`

Axolotl的packing不改dataset的行结构。`process_datasets_for_packing`在`sample_packing`开启时对训练集（以及开启`eval_sample_packing`时的验证集）执行`add_position_ids`，给每条样本补上`position_ids = range(seq_len)`和`length = seq_len`（`trainer.py:92-128`、`358-374`）。与此同时，它先过滤掉labels全为`-100`的样本，避免把完全没有监督信号的样本塞进pack白占slot。`get_dataset_lengths`优先读`length`列，没有`length`就从`position_ids[-1]+1`或`input_ids`长度推（`utils/samplers/utils.py:8-21`）；采样器只需要`lengths`数组，不需要重新遍历`input_ids`。

这个设计的好处是dataset仍然是"一条样本一行"，tokenization缓存、eval数据集和其他sampler都可以复用；代价是`position_ids`与`length`成了隐式契约：如果某个自定义数据管道不产出`position_ids`，后续想靠position reset做attention隔离就会失效；如果`length`与实际长度不一致，装箱时会按错误容量分配，collator拼接后的shape虽然仍可能成立，但边界语义已经错了。

### BatchSampler：first-fit顺序装箱，不是FFD

`MultipackBatchSampler`的输出是嵌套索引`[[idx0, idx1, ...], [idx2, ...]]`。它把`batch_size`解释为"一个batch里包含多少个bin"，`batch_max_len`是每个bin的token容量；`generate_batches`从base sampler取索引，读对应`lengths`，再按是否`sequential`选择`allocate_sequentially`或`pack_parallel`：

```python
# src/axolotl/utils/samplers/multipack.py:323-365（节选）
# Get indices from the sampler
indices = [idx for idx in self.sampler]

# Get lengths of the selected sequences
lengths = self.lengths[indices]

# Pack sequences into bins using either sequential or parallel packing
if self.sequential:
    bins, total_used, total_slots = allocate_sequentially(
        lengths,
        rank=0,
        bin_capacity=self.batch_max_len,
        num_ranks=1,
    )
    # Map bin indices back to original indices
    bins = [[indices[b_idx] for b_idx in bin_indices] for bin_indices in bins]
else:
    # Use parallel packing
    num_processes = self.num_processes or 1
    all_bins = pack_parallel(
        lengths,
        bin_capacity=self.batch_max_len,
        group_size=self.group_size,
        bin_size=self.bin_size or self.batch_max_len,
        num_processes=min(4, num_processes) if num_processes else 4,
        safe_mode=self.safe_mode,
        mp_start_method=self.mp_start_method,
    )

    # Map bin indices back to original indices
    bins = [
        [indices[b_idx] for b_idx in bin_indices] for bin_indices in all_bins
    ]

    # Calculate efficiency statistics
    total_used = lengths.sum()
    total_slots = len(all_bins) * self.batch_max_len
    del all_bins

# Group bins into batches (each batch contains batch_size bins)
batches = [
    bins[i : i + self.batch_size] for i in range(0, len(bins), self.batch_size)
]
```

`pack_group`的docstring写着`"First-Fit Decreasing"`（`multipack.py:69`），但实现本身并没有在装入前排序：`pack_group`按传入的`sequence_lengths`顺序遍历，每个`size`找第一个剩余容量足够且样本数未超过`bin_size`的bin，找不到就开新bin（`multipack.py:85-107`）。同文件里的`ffd_check`确实会把长度降序排序后模拟first-fit（`multipack.py:24-57`），但它在整个仓库里没有被调用；`pack_parallel`只是把`sequence_lengths`切成group后用进程池调用`pack_group`，没有做"Decreasing"排序。用长度`[1,4,8,8]`、容量12、`bin_size=4`实际调用`pack_group`，输入顺序得到3个bin（`[[0,1],[2],[3]]`，填充率`21/36=58.3%`），先降序排序再调用只得到2个bin（填充率`21/24=87.5%`）；同一组数据仅因顺序不同就改变了bin数，这就是缺少排序的直接后果。因此Axolotl的实际装箱算法是"按sampler顺序的first-fit"，并非FFD。

<div align="center">
  <img src="./pics/axolotl-first-fit-vs-ffd.svg" alt="Axolotl pack_group按输入顺序first-fit与降序FFD在lengths=[1,4,8,8]、bin_capacity=12上的装箱效率对照" width="100%">
</div>

`pack_parallel`的并行度在trainer主路径里也有明确上限。`num_processes`为`None`时`generate_batches`先得到`1`，于是`pack_parallel`走单进程分支；即使用户配置了`dataset_num_proc`，`generate_batches`也会把它截到`min(4, num_processes)`（`multipack.py:341-349`）。`pack_parallel`自身虽然支持`max(1, min(num_items // group_size, cpu_count(), 16))`（`multipack.py:151`），但那只在直接调用`pack_parallel`时生效，标准trainer路径不会传入超过4的值。

`pack_group`还有一个`safe_mode`：当bin数已经达到`max_bins`且`safe_mode=True`时会跳过放不进去的样本（`multipack.py:100-106`）。在`generate_batches`里`max_bins`被设为`len(group_lengths)`，所以正常情况不会触发；如果直接调用或`max_bins`配置不当，被跳过的样本不会进入任何bin，这是排查"某些样本没有参与训练"时要检查的边界。

每个bin里样本的顺序由`indices`的顺序和`pack_group`的追加顺序决定；`V2BatchSamplerDataCollatorForSeq2Seq`在拼接时用`enumerate(features_)`生成`attention_mask`的编号，因此bin内第0条样本的mask值是1，第1条是2，依此类推（`batching.py:170-180`）。这个编号只在bin内有效；多个bin拼成一个batch（`multipack_real_batches=True`）时，`B`维是bin的编号，每个bin内的编号都从1重新开始，所以`get_unpad_data`必须先按行重置边界，再按编号连续段计算长度，不能简单对整批求和。

### fetcher与collator：嵌套index变成packed tensor

DataLoader默认的`_MapDatasetFetcher`只理解"一个batch就是一组整数索引"，而`MultipackBatchSampler`给出的是"一组bin，每个bin里是一组索引"。Axolotl在模型加载前调用`apply_multipack_dataloader_patch()`，把`torch.utils.data._utils.fetch._MapDatasetFetcher`替换成自己的版本（`batch_dataset_fetcher.py:12-96`）：

```python
# src/axolotl/monkeypatch/data/batch_dataset_fetcher.py:18-42
def fetch(self, possibly_batched_index):
    if isinstance(possibly_batched_index[0], list):
        # Handle nested structure from MultipackBatchSampler
        data = [None for i in possibly_batched_index]
        for i, possibly_batched_index_ in enumerate(possibly_batched_index):
            if self.auto_collation:
                if (
                    hasattr(self.dataset, "__getitems__")
                    and self.dataset.__getitems__
                ):
                    data[i] = self.dataset.__getitems__(possibly_batched_index_)
                else:
                    data[i] = [self.dataset[idx] for idx in possibly_batched_index_]
            else:
                data[i] = self.dataset[possibly_batched_index_]
    else:
        # Standard batch handling
        if self.auto_collation:
            if hasattr(self.dataset, "__getitems__") and self.dataset.__getitems__:
                data = self.dataset.__getitems__(possibly_batched_index)
            else:
                data = [self.dataset[idx] for idx in possibly_batched_index]
        else:
            data = self.dataset[possibly_batched_index]
    return self.collate_fn(data)
```

遇到嵌套索引时，它逐bin调`dataset.__getitems__`（或逐个`dataset[idx]`），把结果组成`data`后交给collator；普通batch则走原来的路径。这个patch是进程级全局替换，`apply_multipack_dataloader_patch`用`_IS_PATCHED`防重复，并提供`remove_multipack_dataloader_patch`（`batch_dataset_fetcher.py:79-96`）用于清理；训练主路径没有在结束时自动恢复，同一进程内跑完packed训练后再跑非packed数据时，fetcher仍是patched版本，必要时需手动调用`remove_multipack_dataloader_patch()`。

collator把每个bin内的样本拼接。`BatchSamplerDataCollatorForSeq2Seq`把`attention_mask`保持为1，适合依赖position reset的路径；`V2BatchSamplerDataCollatorForSeq2Seq`则把第`i`条样本的mask乘以`i+1`，同时把`position_ids`拼接（不会像AutoModel那样重写每条样本的position，因为它在数据准备阶段已经写成`0..seq_len-1`）：

```python
# src/axolotl/utils/collators/batching.py:170-196（节选）
for i, features_ in enumerate(features):
    for feature in features_[0].keys():
        if feature == "length":
            continue
        if feature == "attention_mask":
            arrays = [
                (i + 1) * np.array(item[feature])
                for i, item in enumerate(features_)
                if feature in item
            ]
            out_features[i][feature] = np.concatenate(arrays)
        elif feature == "position_ids" and self.squash_position_ids:
            arrays = [
                np.array(item[feature]) for item in features_ if feature in item
            ]
            # concatenate, get total length and create arange of new total position ids
            position_ids = np.concatenate(arrays)
            total_length = position_ids.shape[0]
            position_ids = np.arange(total_length)
            out_features[i][feature] = position_ids
        else:
            arrays = [
                np.array(item[feature]) for item in features_ if feature in item
            ]
            out_features[i][feature] = np.concatenate(arrays)

return super().__call__(out_features, return_tensors=return_tensors)
```

注意这里的`i`在内层循环被重新绑定为bin内样本序号，所以编号是1、2、3...；`squash_position_ids`是可选开关，打开后会把整条packed row的position重写成`0..total_length-1`，这会破坏"每条样本从0开始"的reset语义，只应在确实需要连续位置的后端使用。默认`squash_position_ids=False`，`position_ids`保持拼接后的`[0,1,2, 0,1,2,3, 0,1]`形态，这正是后续attention检测边界的依据。基础`DataCollatorForSeq2Seq`的`__call__`会把labels和`position_ids`按`label_pad_token_id=-100`、`position_pad_token_id=0`补到batch内最长长度；若输入没有`attention_mask`，它会在`tokenizer.pad`后删掉自动生成的mask（`batching.py:55-125`）。

### attention隔离：`position_ids`是主路径，`_get_unpad_data`只处理remote code

前面提到，V2 collator会生成带编号的`attention_mask`，但当前Axolotl在受支持的attention backend下会把dataset里原有的`attention_mask`列删掉：`causal.py`把`sample_packing_drop_attention_mask`设为`attn_decontaminates_packing`（`causal.py:274-276`），而后者对支持packing的backend（`flash_attention_2/3`、`flex_attention`、`xformers`、`sage`、`kernels-community/*`）以及`sdpa/eager`返回真（`config.py:1487-1491`）；`_get_dataloader`在同时满足`dataset.column_names`包含`"position_ids"`与`"attention_mask"`、`self.args.sample_packing`为真、以及`self.args.sample_packing_drop_attention_mask`为真这四个条件时，执行`dataset.remove_columns(["attention_mask"])`（`base.py:325-332`）。删除之后，V2 collator输出里就没有`attention_mask`，模型看到的是拼好的`input_ids`与重置的`position_ids`。当前Transformers的packed sequence检测正是从`position_ids`入手的：`find_packed_sequence_indices`对`position_ids`做一阶差分，相邻position差不等于1就切段（`position_diff != 1`，包含重置时的负跳变），HF据此构造块对角mask或varlen元数据；Axolotl的`patch_for_multipack`注释明确说明，in-tree HF模型已经走这条路，2D mask在进入flash attention前会被转成bool，原本编码的segment id不会到达`_get_unpad_data`，所以覆盖它没有作用，于是当前只在`has_remote_code`时替换remote modeling模块里的`_get_unpad_data`：

```python
# src/axolotl/monkeypatch/multipack.py:71-95
def patch_for_multipack(model_type, model_name=None, has_remote_code=False):
    # In-tree HF models handle sample packing natively via position_ids
    # (transformers `_is_packed_sequence` / `find_packed_sequence_indices`): the 2D
    # mask is cast to bool before flash attention, so the segment ids we encode in
    # it never reach `_get_unpad_data` and overriding it there is a no-op. Only
    # remote-code modeling files that call `_get_unpad_data` directly on the raw
    # segment-id mask still need the override.
    if has_remote_code:
        patch_remote(model_name)

    if model_type == "mixtral" and is_deepspeed_zero3_enabled():
        patch_mixtral_moe_forward_zero3()


def patch_remote(model_name):
    model_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    # we need to load the model here in order for modeling_* to be available
    with init_empty_weights():
        AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    parts = model_config.__class__.__module__.split(".")
    parts[-1] = parts[-1].replace("configuration_", "modeling_", 1)
    module_name = ".".join(parts)
    modeling_arch = importlib.import_module(module_name)
    if hasattr(modeling_arch, "_get_unpad_data"):
        modeling_arch._get_unpad_data = get_unpad_data
```

也就是说，当前主路径是`position_ids` reset配合HF原生packed sequence检测，`_get_unpad_data` patch仅用于remote-code兼容；`patch_manager`的`_apply_multipack_patches`仍然会在`model_config_type`属于`SUPPORTED_MULTIPACK_MODEL_TYPES`、`attn_supports_packing`且`sample_packing`时调用`patch_for_multipack`，但该函数会根据`has_remote_code`决定是否真的改写`_get_unpad_data`（`patch_manager.py:888-915`）。如果用户开了`sample_packing`却选了`attn_decontaminates_packing`为假的attention backend（`validation.py:188`、`config.py:1487-1491`，即不在`ATTN_IMPLS_SUPPORTING_PACKING`且不是`sdpa`/`eager`），validation只打warning，不会硬失败（`validation.py:186-203`）；这会导致一类容易忽略的静默配置，packing的拼接照常发生，但跨样本隔离可能没有生效。

对于确实走带编号mask或remote code的路径，`get_unpad_data`不能简单用`attention_mask.sum(dim=-1)`算序列长度（因为编号值本身大于1，求和会把编号加进去）；当前实现先由`get_max_seqlen_in_batch`用相邻编号变化找segment起点，再统计每段长度：

```python
# src/axolotl/monkeypatch/utils.py:25-57（节选）
def get_max_seqlen_in_batch(attention_mask: torch.Tensor) -> torch.Tensor:
    bsz, slen = attention_mask.shape
    flat = attention_mask.reshape(-1)
    # A token begins a new document when its id differs from the previous token.
    seg_start = torch.ones_like(flat, dtype=torch.bool)
    seg_start[1:] = flat[1:] != flat[:-1]
    # Force a boundary at every row start so equal ids in adjacent rows (e.g. two
    # rows each fully filled by a single document) are not merged into one segment.
    seg_start = seg_start.view(bsz, slen)
    seg_start[:, 0] = True
    seg_start = seg_start.reshape(-1)

    start_idx = seg_start.nonzero().flatten()
    end_idx = torch.cat([start_idx[1:], start_idx.new_full((1,), flat.numel())])
    lengths = (end_idx - start_idx).to(dtype=torch.int32)
    # Drop padding runs (id == 0).
    return lengths[flat[start_idx] != 0]


def get_unpad_data(attention_mask: torch.Tensor):
    device = attention_mask.device
    seqlens_in_batch = get_max_seqlen_in_batch(attention_mask)
    indices = torch.nonzero(attention_mask.flatten()).flatten()
    # flash_attn's varlen API wants a Python int for max_seqlen; this is the only
    # remaining device->host sync and is kept solely for that ABI.
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(
        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0)
    ).to(device=device)
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )
```

对`attention_mask = [[1,1,1,2,2,3,3,3,3,0,0]]`做实际调用，会得到`seqlens=[3,2,4]`、`cu_seqlens=[0,3,5,9]`、`max_seqlen=4`，以及非零token的flat index。`seg_start[:, 0] = True`是为了防止两个batch行首尾编号相同被合并，这是处理`multipack_real_batches=True`时很容易忽略的细节。Gemma3/Gemma4这类transformers masking路径还会在`compute_loss`里删掉`attention_mask`，让`masking_utils`走position reset检测（`base.py:425-436`）；这是局部输入修正，不是全局DataLoader patch。

### 每个rank的负载与loss边界

Axolotl的每个rank都会构造自己的`MultipackBatchSampler`：`_get_train_sampler`在`use_sample_packing`时把`RandomSampler(train_dataset)`包装成`MultipackBatchSampler`（`base.py:199-215`），`DataLoader`以`batch_sampler=sampler`创建后再交给`accelerator.prepare`（`base.py:299-346`）。在分布式下，Accelerate的`prepare_data_loader`会把batch sampler包进`BatchSamplerShard`，让各rank取不同的bin；`MultipackBatchSampler.__len__`会多次采样batch数、取最小值，并通过`gather_len_batches`的`reduce_and_broadcast`在所有rank间取全局最小长度（`multipack.py:432-473`），`__iter__`再把本地batches截到`_len_across_ranks`（`multipack.py:383-393`）。因此每个rank的步数一致，但"装箱在哪个rank做"与AutoModel不一样：AutoModel是先在每个rank物化完整packed Dataset、再由`StatefulDistributedSampler`分片；Axolotl是每个rank对单样本数据集做装箱、再由Accelerate把bin轮流分给各rank。两者都会在每rank上执行packing计算，但AutoModel的packing结果是一个永久Dataset，Axolotl的结果是按epoch动态缓存的`_batches`，`set_epoch`会清空缓存（`multipack.py:305-308`），从而支持每个epoch用新shuffle重新装箱。

`batch_max_len`与`batch_size`的分叉在`_create_multipack_sampler`里（`base.py:155-164`）：`multipack_real_batches=True`时`batch_size=per_device_train_batch_size`、`batch_max_len=max_seq_length`，也就是一个batch包含多个长度为`sequence_len`的bin；否则`batch_size=1`，`train_batch_size`取`self.state.train_batch_size or self.args.per_device_train_batch_size`，再令`batch_max_len=train_batch_size*max_seq_length`，一个batch只有一个超长bin，bin内装下多个样本。`causal.py`在用户没有显式设置`multipack_real_batches`时，令它等于`not attn_supports_packing`（`causal.py:278-282`）：支持varlen packing的backend默认走"合并成大bin"的`[1, micro*seq]`形状，不支持varlen的backend默认保留真实batch维，靠4D mask或`position_ids`隔离。这个默认值解释了为什么同样是`micro_batch_size=8, sequence_len=1024`，有的配置得到`(8, 1024)`，有的得到`(1, 8192)`；测试`test_packed_dataset.py`固定了`multipack_real_batches=False`，因此断言`(1, 8192)`。

Loss方面，Axolotl没有为packing单独实现一个"按`cu_seqlens`切loss"的函数；它依赖labels已经在数据准备或tokenization时写成`-100`表示忽略，collator在padding时也使用`label_pad_token_id=-100`，训练端照常调用模型的causal LM loss。`compute_loss`中与token统计相关的`include_tkps`分支会对`labels != -100`计数并做`all_reduce`（`base.py:386-411`），但这是吞吐统计，不是attention或loss的隔离机制。也就是说，Axolotl把"哪些token算loss"视为tokenizer和数据列的职责，把"哪些token能互相看"视为attention backend与position/mask元数据的职责；packing本身不引入新的loss函数或梯度通信。

### 配置边界：哪些组合被code允许，哪些只是warning

Axolotl的packing配置面比AutoModel更分散，因为`sample_packing`会联动`eval_sample_packing`、`pad_to_sequence_len`、`multipack_real_batches`、`sample_packing_drop_attention_mask`和attention backend。几项硬约束和软警告需要分开看：

- `sample_packing`与RL/KTO硬冲突：`validation.py`在`rl`或`kto`开启时直接`ValueError`（`validation.py:688-698`）；`batch_flattening`显式开启与`sample_packing`也冲突（`validation.py:979-980`）。
- `sample_packing`与`context_parallel_size>1`同时开启时，要求`micro_batch_size=1`，否则抛`ValueError`（`validation.py:1659-1663`）；且`context_parallel_size>1`要求`attn_uses_flash_lib`（`validation.py:1652-1657`）。这是Axolotl对CP+packing的现存约束：packing本身没有为CP生成`cu_seqlens`或做序列级分片，它依赖ring-flash-attn的序列并行路径，和AutoModel把`cp_size`写进`pack_dataset`的做法不同。
- `sample_packing`没有配套的decontamination attention backend时，`check_sample_packing_without_attention`（检查`not self.attn_decontaminates_packing`，`validation.py:186-203`）只打warning，不会阻止训练；此时跨样本隔离可能缺失。
- `max_packed_sequence_len`已是废弃字段，`deprecated.py:29-34`的validator会在该字段为真值时直接`raise DeprecationWarning`；当前有效容量由`sequence_len`、`micro_batch_size`和`multipack_real_batches`共同决定。
- streaming/pretraining走的是另一条路径：`wrap_streaming_dataset`会把数据提前编码成packed chunks，并使用`PretrainingBatchSamplerDataCollatorForSeq2Seq`；SFT streaming强制`multipack_attn=True`，pretraining才尊重`pretrain_multipack_attn`。这条路径与标准SFT的sampler/DataLoader patch不同，不能把两者的行为互相套用。

## 为什么长成两个样子：对比与代价

把两个框架的packing放到同一张表里，差别不只落在算法上，更落在"边界元数据由谁持有"以及"和后端/并行的耦合点"上：

| 维度 | NeMo AutoModel（经典THD路径） | Axolotl |
| --- | --- | --- |
| 装箱发生层 | 数据集构建阶段，loader里的`pack_dataset`把样本拼成packed Dataset | BatchSampler层，`MultipackBatchSampler`输出嵌套index |
| 装箱算法 | 贪心顺序装箱，按dataset顺序追加，单遍`O(n)`；另有NEAT的greedy knapsack | `pack_group`按sampler顺序first-fit；`ffd_check`未被调用；`allocate_sequentially`为next-fit |
| 样本顺序 | 默认保留shuffle后的顺序；NEAT会按长度降序重排 | 默认按base sampler输入顺序；仅`pack_group`的docstring误写为First-Fit Decreasing，且`ffd_check`未被调用 |
| 边界元数据 | `seq_lens`+`seq_lens_padded`，转THD后生成`cu_seqlens`/`cu_seqlens_padded`；`position_ids`每条重置 | `length`给sampler，`position_ids`每条重置；可选编号`attention_mask`/`cu_seqlens` |
| attention接入 | collator不造mask，模型/TE消费`cu_seqlens`/`seq_lens`；`ThdPackingConfig`要求模型支持`seq_lens` | in-tree HF通过`position_ids` reset检测；remote code/编号mask走`_get_unpad_data` patch |
| CP集成 | 原生集成：每条序列补到`2*cp_size`倍数，`thd_get_partitioned_indices`按token切到CP rank | 不做CP专用packing分片；CP作为独立特性，与packing同开只要求`micro_batch_size=1` |
| 典型batch shape | collator保持`[B, S]`，THD后摊平；PP可按batch切microbatch | Flash类默认`[1, micro*seq]`；`multipack_real_batches=True`时为`[micro, seq]` |
| 每rank负载 | 每rank物化packed Dataset，之后sampler分片packs；CP rank再分token | 每rank构造sampler装箱，Accelerate用`BatchSamplerShard`包装batch sampler并分片bins；`__len__`跨rank取最短batch数 |
| 主要成本 | 数据物化、dataset契约（`position_ids`/`seq_lens`已写入）、CP补齐浪费、需模型支持`seq_lens`/TE | DataLoader/attention patch的私有API风险、attention backend兼容性、每rank装箱CPU开销、无bin级CP |

**为什么AutoModel不把packing留在sampler里？**因为它的训练路径把`seq_lens`、`position_ids`以及CP的`2*cp_size`补齐当作模型forward的输入契约：`packed_sequence_thd_collater`要产出`seq_lens`/`seq_lens_padded`，`ThdPackingConfig`要求模型`supports_seq_lens`，`process_input_for_thd`在训练循环里根据这些字段生成`cu_seqlens`，CP还要在packing阶段就把每条序列补到可被CP切分的长度。如果packing只在sampler里做，Dataset行和模型forward之间就缺少稳定的`seq_lens`字段，TE/CP也没法在`pack_dataset`阶段做长度补齐；此外AutoModel还要支持PP按batch切microbatch，先物化pack、再由sampler分片可以把"装箱"和"并行切分"解耦。代价是dataset需要额外物化`position_ids`、`seq_lens`与`seq_lens_padded`等字段，pack结果随dataset固化，CP补齐会占用额外slot，并且不是所有模型都能走`seq_lens`路径（不支持时loader会warning并禁用packing）。

**为什么Axolotl不把packing做成packed Dataset？**因为它的数据管道原本就围绕HF `Dataset`/tokenizer缓存和Trainer的`DataLoader`构建，把Dataset永久改写成packed samples会失去"每条样本一行"的复用与epoch级重新装箱能力；`MultipackBatchSampler`让dataset保持原样，只改变batch的索引结构，`set_epoch`清缓存后即可按新随机顺序重新装箱，代价是必须patch PyTorch DataLoader的fetcher，并且collator与attention必须理解嵌套bin。它选择`position_ids` reset作为边界主路径，也是因为HF Transformers已经原生支持从position跳变检测packed sequence；这让Axolotl可以少写一套THD转换和CP逻辑，但把兼容性压在了attention backend和Transformers版本上。当前Axolotl的实际路径是"first-fit + `position_ids`原生检测 + remote-code-only patch"，这正是理解两个框架设计取舍的关键差异。

两个框架当前都保留了补充路径：AutoModel增加了`neat`的greedy knapsack策略，用更高的装箱效率处理不要求CP/THD的场景，同时显式丢弃`cp_size`；Axolotl则把packing的attention隔离收敛到"位置编码原生支持 + remote code兼容"，并配套了`sample_packing_drop_attention_mask`与backend能力表。两边的代码都指向同一个工程结论：**packing的算法本身很简单，真正决定工程形态的是"边界元数据放在哪一层、由谁消费"。**如果数据管道需要CP、PP、TE等明确的模型输入契约，AutoModel的物化路线更顺；如果希望dataset保持单样本、按epoch重排并复用HF原生varlen能力，Axolotl的sampler路线更自然。代价也会跟着选择走：前者把复杂度放在数据物化与CP补齐上，后者把复杂度放在sampler/DataLoader patch与attention backend兼容上。

## 正确性边界对照

把本文核验到的边界按数据层、attention层、并行层和配置层收拢成对照表，方便实现或排障时逐项核对：

| 边界 | 当前实现的行为 | 需要读者验证的点 |
| --- | --- | --- |
| 超长样本 | AutoModel `pack_dataset`默认`drop_long_samples=True`，超长样本会被跳过；`drop_long_samples=False`时抛`ValueError`；Axolotl在数据准备阶段会过滤超长/无监督样本，`sequence_len`是sampler容量上限 | 超长样本被丢弃还是报错取决于配置与数据准备阶段，不能只看packing函数 |
| CP补齐 | AutoModel每条序列补到`2*cp_size`的倍数；`seq_lens`保留原长，`seq_lens_padded`包含CP与pack补齐 | `cp_size>1`时务必确认模型支持`supports_cp_with_sequence_packing`，且`_shard_thd_chunk_for_te`输出的整包`cu_seqlens`与`cp_size`/`cp_rank`被TE正确消费 |
| 真实长度与padded长度 | `cu_seqlens`由`seq_lens`生成，`cu_seqlens_padded`由`seq_lens_padded`生成；尾部pad在`cp_size==1`时被吸收进`cu_seqlens[-1]` | 不要用`cu_seqlens_padded`的cumsum当成真实序列边界；PP loss的fallback依赖`cu_seqlens`的语义 |
| pad id冲突 | `padding_mask`优先由pack布局推导；无`seq_lens`时才按token值比较，且检测到pad id也作为内容出现会抛错 | 当`pad_token_id`等于EOS等内容token时，不要依赖token值判断padding |
| position ids | AutoModel每条样本从0开始，pack尾部padding继续递增；Axolotl在数据准备时写`0..len-1`，collator默认保留reset，`squash_position_ids=True`会覆盖为连续值 | 关闭reset或使用`squash_position_ids`会破坏position-based边界检测，需要与attention backend对齐检查 |
| loss mask | AutoModel：CP/pack padding的labels为`-100`；`loss_mask`在pack前折叠；`MaskedCrossEntropy`默认忽略`-100`；PP THD额外把`cu_seqlens`传给loss遮边界。Axolotl：labels在数据准备与collator padding时写`-100`，训练端按普通causal LM loss处理 | 如果自定义loss不忽略`-100`或不接受`cu_seqlens`，需要单独检查；`padding_mask`不是loss的唯一来源 |
| Axolotl attention backend | `attn_decontaminates_packing`为假时只有warning；`patch_for_multipack`只对remote code调`_get_unpad_data`；in-tree模型走position reset | 选`sdpa/eager`时应确认`attn_decontaminates_packing`与`sample_packing_drop_attention_mask`的状态；不要假设所有带编号mask都会进`_get_unpad_data` |
| Axolotl sampler/rank | `pack_group`是first-fit、不排序；`ffd_check`未被调用；默认`num_processes`下`generate_batches`走单进程，配置后最多截到4；`__len__`跨rank取最短batch数并截断本地bins | 不要把docstring的FFD和直接调用时的并行度当成trainer默认行为；多rank下被截断的bins不会再被消费，`drop_last`会丢掉不完整batch |
| Axolotl `multipack_real_batches` | 默认由`attn_supports_packing`推导：支持varlen时为`False`（`[1, micro*seq]`），否则为`True`（保留batch维） | 代码按`batch_size`或`micro_batch_size`解释`batch_max_len`时容易错；以`_create_multipack_sampler`传入的`batch_size`/`batch_max_len`为准 |
| CP+packing组合 | AutoModel把CP纳入packing；Axolotl只要求`micro_batch_size=1`且走flash/ring路径，没有为packing生成CP分片 | 不要把"支持CP"与"packing本身做CP分片"混为一谈 |

## 验证范围与复现

本文的所有数值示例（`seq_lens`、`seq_lens_padded`、`cu_seqlens`、`cu_seqlens_padded`、`position_ids`、`padding_mask`、Axolotl `pack_group`与`get_unpad_data`输出）均通过在本地CPU上调用两个仓库锁定commit的源码验证得到；GPU端到端TE/CP/PP训练、吞吐或填充率基准测试，以及AutoModel的NEAT/mRoPE多chunk、Axolotl的streaming pretraining与多机多rank `BatchSamplerShard`行为属于源码级路径核对，未做GPU运行测量。若要针对具体数据集的长度分布评估框架装箱效率，建议在目标语料上直接用两侧实现做离线回放。

可复算的最小CPU验证脚本位于[codes/check_packing_geometry.py](./codes/check_packing_geometry.py)，该脚本直接调用NeMo AutoModel（commit `cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6`）与Axolotl（commit `c8440999d34f0b4a2c4f4383f4fd84067c9aba44`）源码，复现正文中的`pack_dataset`、`process_input_for_thd`、`pack_group`和`get_unpad_data`断言，不涉及GPU训练或吞吐benchmark。

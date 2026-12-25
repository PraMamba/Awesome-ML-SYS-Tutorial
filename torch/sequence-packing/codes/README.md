# codes：sequence packing 几何检查

`check_packing_geometry.py` 用来复核正文中的 pack、THD、`cu_seqlens` 与 Axolotl BinSampler 数字。它直接调用两个基线仓库的实现，因此需要 AutoModel 与 Axolotl 的工作树。

## 运行

> 路径说明：下面的 `AUTOMODEL_REPO` / `AXOLOTL_REPO` 是本机工作区路径，读者请替换成自己检出的对应 commit 源码树（或等价 worktree）。

```bash
AUTOMODEL_REPO=/workspace/algorithm/Automodel/.worktrees/source_code_analysis \
AXOLOTL_REPO=/workspace/algorithm/axolotl/.worktrees/source_code_analysis \
    python3 check_packing_geometry.py
```

AutoModel 应指向 commit `cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6` 的等价源码树，Axolotl 应指向 commit `c8440999d34f0b4a2c4f4383f4fd84067c9aba44`。脚本只依赖 CPU 与两仓库的 Python 包（`datasets`、`numpy`、`numba` 等），不运行训练、不需要 GPU/TE/FlashAttention。

## 它复算的内容

1. AutoModel `pack_dataset`：`pack=10, cp_size=1, lengths=[3,4,2,5]`，得到两个 pack 的 `input_ids/labels/position_ids/seq_lens/seq_lens_padded`；
2. 同一个 pack 经 `packed_sequence_thd_collater` 与 `process_input_for_thd` 后，`cu_seqlens`、`cu_seqlens_padded`、`max_seqlen`、`padding_mask` 的实际值；
3. AutoModel `cp_size=2, pack=12, lengths=[3,5,2,6]` 的 CP 补齐与 `seq_lens`/`seq_lens_padded`；
4. 原稿 THD 示例输入在当前 `process_input_for_thd` 下的实际输出；
5. Axolotl `pack_group` 在 `[10,12,8,6]` 与顺序敏感的 `[1,4,8,8]`（容量 12）上的 bin 划分，验证它按输入顺序 first-fit、不会先排序；
6. Axolotl `get_unpad_data` 对编号 mask `[1,1,1,2,2,3,3,3,3,0,0]` 的结果。

## 本次结果（2026-12-22，CPU）

关键输出：

```text
cp_size=1: seq_lens=[[3,4,2],[5]], seq_lens_padded=[[3,4,3],[10]]
           cu_seqlens=[0,3,7,10], has cu_seqlens_padded=False
cp_size=2: cu_seqlens=[0,3,8,10,16], cu_seqlens_padded=[0,4,12,16,24], max_seqlen=6
old-doc example: cu_seqlens=[0,3,5,11], cu_seqlens_padded=[0,4,6,12]
Axolotl [1,4,8,8] capacity 12: bins=[[0,1],[2],[3]] (unsorted) vs 2 bins (sorted)
Axolotl unpad: cu_seqlens=[0,3,5,9], max_seqlen=4
```

脚本末尾有断言，若基线行为变化会直接失败。它不测量 packing 效率、吞吐或显存，正文也没有采用原稿里无法复现的效率/加速比数字。

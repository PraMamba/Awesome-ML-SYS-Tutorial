# codes：CP padding 与 unpack 切片的纯 CPU 复算

这个目录只有一个脚本，用来复算 slime FSDP2 历史快照（`a10573072f80dd8b2dc74ad2e26f57623e4774e7`）里 CP padding 与 `unpack_sequences` 的切片算术，对应文章《被移除的FSDP2后端：slime最后一个成熟快照的机制走读》§3.2 与 §7 的「多序列 + padding 错位」观察。

## 文件

- `check_cp_pack_slice.py`：纯 Python 脚本，不导入 `torch`、不初始化分布式、不起 Ray，只按源码公式复算长度与切片。
- `README.md`：本说明。

脚本复刻的源码位置（固定 commit `a10573072f80dd8b2dc74ad2e26f57623e4774e7`）：

- `slime/backends/fsdp_utils/data_packing.py:43-99`：`pack_sequences` 的字段拼接、`position_ids` 重置与 `cu_seqlens` 构造；
- `slime/backends/fsdp_utils/data_packing.py:165-185`：`pad_packed_sequence_with_cp` 的 pad 公式与 `cu_seqlens[-1]` 更新；
- `slime/backends/fsdp_utils/data_packing.py:115-143`：`unpack_sequences` 的 pad 检测与 `log_probs`/`entropy` 切片。

## 运行

```bash
cd rlhf/slime/fsdp2-internals/codes
python3 check_cp_pack_slice.py
```

需要 Python 3.9+，没有第三方依赖。

## 复算结果（2026-12-22）

关键用例 A：3 条序列长度 `[5, 5, 3]`、response 长度 `[2, 2, 2]`、`cp_size=4`。

- 拼接后 13 个 token，`cu_seqlens=[0, 5, 10, 13]`；
- padding 3 个 0 后 16 个 token，`cu_seqlens=[0, 5, 10, 16]`，`pad_length=3`；
- `cur_log_probs` 张量长度为 `16-1=15`；
- 期望的 response logprob 切片：seq0 `[2:4]`、seq1 `[7:9]`、seq2 `[10:12]`；
- 源码公式给出的切片：seq0 `[-1:1]`（Python 负索引下取到空列表）、seq1 `[4:6]`、seq2 `[10:12]`；
- 因此 seq0/seq1 切片错位，只有最后一条序列正确。

对照用例：

- C（单序列 `[13]`、response 5、`cp_size=4`）：公式给出 `[7:12]`，与期望一致；
- D（`[5, 7]`、无 padding）：公式与期望一致。

## 边界

- 这只是按源码公式做的**静态复算**，不是 slime 训练复现。它证明的是「按 `data_packing.py:139-143` 的表达式，在多序列且 `pad_length>0` 时，非末尾序列的切片会前移 `pad_length`」。
- 没有在 GPU 上运行 CP 训练，也没有构造真实 `rollout_data`，因此无法判断真实配置是否触发（例如 CP 只用于单条超长序列，或总长度恰好被 `cp_size` 整除时不会触发）。
- 不能据此断言移除 CP 或移除 FSDP 后端的动机；相关提交只给出标题与 diff。

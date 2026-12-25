# codes：DCP consolidation 几何检查

`check_consolidation_geometry.py` 用来复核正文里「缺一个 shard 时 consolidation 会静默写出较小张量」的实验。它直接调用 AutoModel 基线源码里的 `consolidate_safetensors_files`，因此需要一个包含该 commit 的 AutoModel 工作树。

## 运行

> 路径说明：下面的 `AUTOMODEL_REPO` / `AXOLOTL_REPO` 是本机工作区路径，读者请替换成自己检出的对应 commit 源码树（或等价 worktree）。

```bash
AUTOMODEL_REPO=/workspace/algorithm/Automodel/.worktrees/source_code_analysis \
    python3 check_consolidation_geometry.py
```

`AUTOMODEL_REPO` 应指向 commit `cdd19fc5fbf78cb4058b98dc455e2d7ee9af38e6`（或源码树等价的 worktree）。脚本只依赖 CPU、`torch`、`safetensors`，不需要 GPU 或 `transformer_engine`。

## 它做什么

1. 在临时目录写入两个合成 shard：
   - shard 0：`w`（4×4 int64）的列切片 `[0:2]`，`saved_offsets=[0,0]`；以及 `b`（长度 4），`saved_offsets=[0]`；
   - shard 1：`w` 的列切片 `[2:4]`，`saved_offsets=[0,2]`。
2. 调用 `consolidate_safetensors_files({"w": 1, "b": 1})`，打印输出文件、形状、内容与索引。
3. 删除 shard 1 后重复，观察是否报错以及输出形状。

## 本次结果（2026-12-22，CPU）

```text
[complete] output files: ['model-00001-of-00001.safetensors', 'model.safetensors.index.json']
[complete] w shape: (4, 4) equal: True
[complete] b shape: (4,)
[complete] index: {"metadata": {"total_size": 160}, "weight_map": {"b": "model-00001-of-00001.safetensors", "w": "model-00001-of-00001.safetensors"}}
[missing shard] no error; w shape: (4, 2) equal original: False equals left half: True
```

`total_size=160` 的口径是 `w` 的 16 个 int64（128 字节）加 `b` 的 4 个 int64（32 字节），不含 JSON header；这里用 int64 只是为了构造方便，正文两卡例子的 `15.625 MiB` 是 BF16 口径。

注意：脚本只复算 header 元数据与拼接几何，不启动 DCP 进程、不测吞吐，也不代表完整训练保存流程。

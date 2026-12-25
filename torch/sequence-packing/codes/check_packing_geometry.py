#!/usr/bin/env python3
"""Minimal CPU check for AutoModel vs Axolotl sequence-packing geometry.

Calls the actual baseline implementations from the two checkouts supplied via
``--automodel-repo`` / ``--axolotl-repo`` (or the ``AUTOMODEL_REPO`` /
``AXOLOTL_REPO`` environment variables).  It records the concrete numbers used
in the article:

* AutoModel ``pack_dataset`` for lengths [3, 4, 2, 5] at pack size 10;
* AutoModel ``pack_dataset`` with ``cp_size=2`` for [3, 5, 2, 6], then the THD
  collator and ``process_input_for_thd`` (cu_seqlens vs cu_seqlens_padded);
* Axolotl ``pack_group`` for [10, 12, 8, 6] (showing it is first-fit in input
  order, not a sorted FFD);
* Axolotl ``get_unpad_data`` on a segment-id attention mask.

This is a pure CPU geometry check.  It does not run training, measure
throughput, or exercise Transformer Engine / FlashAttention kernels.

Example:
    AUTOMODEL_REPO=/path/to/Automodel \\
    AXOLOTL_REPO=/path/to/axolotl \\
        python3 check_packing_geometry.py
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--automodel-repo", default=os.environ.get("AUTOMODEL_REPO"))
    parser.add_argument("--axolotl-repo", default=os.environ.get("AXOLOTL_REPO"))
    args = parser.parse_args()
    if not args.automodel_repo or not args.axolotl_repo:
        parser.error("pass --automodel-repo/--axolotl-repo or set AUTOMODEL_REPO/AXOLOTL_REPO")

    sys.path.insert(0, os.path.abspath(args.automodel_repo))
    import numpy as np
    import torch
    from datasets import Dataset

    from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset
    from nemo_automodel.components.datasets.utils import packed_sequence_thd_collater
    from nemo_automodel.components.distributed.thd_utils import process_input_for_thd

    def auto_model_dataset(lengths):
        samples = []
        next_token = 1
        for n in lengths:
            samples.append(list(range(next_token, next_token + n)))
            next_token += n
        return Dataset.from_dict({"input_ids": samples, "labels": samples})

    print("== AutoModel pack_dataset, cp_size=1, pack=10, lengths=[3,4,2,5] ==")
    packed = pack_dataset(
        auto_model_dataset([3, 4, 2, 5]),
        split="train",
        packed_sequence_size=10,
        padding_idx=0,
        cp_size=1,
    )
    data = packed.to_dict()
    for key in ["input_ids", "labels", "position_ids", "seq_lens", "seq_lens_padded"]:
        print(f"{key}: {data[key]}")
    collated = packed_sequence_thd_collater([packed[0]])
    thd = process_input_for_thd(collated)
    print("cu_seqlens:", thd["cu_seqlens"].tolist(), "has cu_seqlens_padded:", "cu_seqlens_padded" in thd)
    print("max_seqlen:", int(thd["max_seqlen"]), "padding_mask:", thd["padding_mask"].tolist())

    print("\n== AutoModel cp_size=2, pack=12, lengths=[3,5,2,6] ==")
    packed2 = pack_dataset(
        auto_model_dataset([3, 5, 2, 6]),
        split="train",
        packed_sequence_size=12,
        padding_idx=0,
        cp_size=2,
    )
    data2 = packed2.to_dict()
    for key in ["input_ids", "labels", "position_ids", "seq_lens", "seq_lens_padded"]:
        print(f"{key}: {data2[key]}")
    collated2 = packed_sequence_thd_collater([packed2[0], packed2[1]])
    thd2 = process_input_for_thd(collated2)
    for key in ["cu_seqlens", "cu_seqlens_padded"]:
        print(f"{key}: {thd2[key].tolist()}")
    print("max_seqlen:", int(thd2["max_seqlen"]))

    print("\n== AutoModel THD example from the old doc ==")
    old_doc_batch = {
        "input_ids": torch.tensor([[1, 2, 3, 99, 4, 5], [6, 7, 8, 9, 10, 11]]),
        "labels": torch.tensor([[2, 3, 99, 4, 5, 6], [7, 8, 9, 10, 11, 12]]),
        "position_ids": torch.tensor([[0, 1, 2, 0, 0, 1], [0, 1, 2, 3, 4, 5]]),
        "seq_lens": torch.tensor([[3, 2], [6, -1000]]),
        "seq_lens_padded": torch.tensor([[4, 2], [6, -1000]]),
    }
    old_out = process_input_for_thd(old_doc_batch)
    print("cu_seqlens:", old_out["cu_seqlens"].tolist())
    print("cu_seqlens_padded:", old_out["cu_seqlens_padded"].tolist())

    # Axolotl import: its package lives under <repo>/src.
    sys.path.insert(0, os.path.join(os.path.abspath(args.axolotl_repo), "src"))
    from axolotl.monkeypatch.utils import get_unpad_data
    from axolotl.utils.samplers.multipack import pack_group

    print("\n== Axolotl pack_group: first-fit in input order, not sorted FFD ==")
    for lengths in ([10, 12, 8, 6], [12, 10, 8, 6]):
        arr = np.array(lengths, dtype=np.int32)
        bins = pack_group(arr, 0, 24, len(arr), 3, True)
        used = sum(int(arr[i]) for b in bins for i in b)
        print(f"lengths={lengths} -> bins={bins} used={used} slots={len(bins)*24}")
    order_sensitive = [1, 4, 8, 8]
    arr = np.array(order_sensitive, dtype=np.int32)
    bins_unsorted = pack_group(arr, 0, 12, len(arr), 4, True)
    bins_sorted = pack_group(np.sort(arr)[::-1].copy(), 0, 12, len(arr), 4, True)
    print(f"capacity=12 lengths={order_sensitive} -> bins={bins_unsorted}; sorted -> bins={bins_sorted}")

    print("\n== Axolotl get_unpad_data on numbered mask ==")
    mask = torch.tensor([[1, 1, 1, 2, 2, 3, 3, 3, 3, 0, 0]])
    indices, cu_seqlens, max_seqlen = get_unpad_data(mask)
    print("indices:", indices.tolist())
    print("cu_seqlens:", cu_seqlens.tolist(), "max_seqlen:", max_seqlen)

    # Basic assertions so the script fails loudly if upstream behavior changes.
    assert data["seq_lens"] == [[3, 4, 2], [5]]
    assert data["seq_lens_padded"] == [[3, 4, 3], [10]]
    assert thd["cu_seqlens"].tolist() == [0, 3, 7, 10]
    assert "cu_seqlens_padded" not in thd
    assert thd2["cu_seqlens"].tolist() == [0, 3, 8, 10, 16]
    assert thd2["cu_seqlens_padded"].tolist() == [0, 4, 12, 16, 24]
    assert old_out["cu_seqlens"].tolist() == [0, 3, 5, 11]
    assert old_out["cu_seqlens_padded"].tolist() == [0, 4, 6, 12]
    assert pack_group(np.array([10, 12, 8, 6], dtype=np.int32), 0, 24, 4, 3, True) == [[0, 1], [2, 3]]
    assert len(bins_unsorted) == 3 and len(bins_sorted) == 2
    assert cu_seqlens.tolist() == [0, 3, 5, 9]
    print("\nAll geometry assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

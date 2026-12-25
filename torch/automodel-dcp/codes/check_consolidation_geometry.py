#!/usr/bin/env python3
"""Minimal CPU check for AutoModel DCP-safeTensors consolidation geometry.

This calls the actual baseline implementation of
``consolidate_safetensors_files`` from the AutoModel checkout given by
``--automodel-repo`` (or the ``AUTOMODEL_REPO`` environment variable).  It
writes two synthetic shards following the header convention produced by
``_backports/filesystem.py`` (chunk ``shape`` plus ``DCP_SHARDING_INFO``
``saved_offsets``), then checks:

1. full consolidation reconstructs the 4x4 tensor by column shards;
2. removing one shard makes consolidation silently write a 4x2 tensor.

See ``docs/research/source-verification.md`` in the article directory for the
recorded run.  This is a metadata/texture check only; it does not run DCP or
a GPU training job.

Usage:
    AUTOMODEL_REPO=/path/to/Automodel \\
        python3 check_consolidation_geometry.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--automodel-repo",
        default=os.environ.get("AUTOMODEL_REPO"),
        help="Path to the AutoModel checkout at the pinned baseline commit.",
    )
    args = parser.parse_args()
    if not args.automodel_repo:
        parser.error("pass --automodel-repo or set AUTOMODEL_REPO")

    sys.path.insert(0, os.path.abspath(args.automodel_repo))
    import torch
    from safetensors.torch import load_file, save_file

    from nemo_automodel.components.checkpoint._backports.consolidate_hf_safetensors import (
        consolidate_safetensors_files,
    )

    root = tempfile.mkdtemp(prefix="dcp_consolidation_geometry_")
    inp = os.path.join(root, "model")
    out = os.path.join(root, "consolidated")
    os.makedirs(inp)
    os.makedirs(out)

    # Full logical tensor w: 4x4 int64; split into two column shards.
    w = torch.arange(16).reshape(4, 4)
    shard0 = {"w": w[:, :2].contiguous(), "b": torch.arange(4)}
    meta0 = {
        "DCP_SHARDING_INFO": json.dumps(
            {"w": {"saved_offsets": [0, 0]}, "b": {"saved_offsets": [0]}}
        ),
        "DCP_VERSION": "1.0",
        "format": "pt",
    }
    save_file(
        shard0,
        os.path.join(inp, "shard-00001-model-00001-of-00001.safetensors"),
        metadata=meta0,
    )
    shard1 = {"w": w[:, 2:].contiguous()}
    meta1 = {
        "DCP_SHARDING_INFO": json.dumps({"w": {"saved_offsets": [0, 2]}}),
        "DCP_VERSION": "1.0",
        "format": "pt",
    }
    save_file(
        shard1,
        os.path.join(inp, "shard-00002-model-00001-of-00001.safetensors"),
        metadata=meta1,
    )

    consolidate_safetensors_files(inp, out, {"w": 1, "b": 1}, num_threads=1)
    got = load_file(os.path.join(out, "model-00001-of-00001.safetensors"))
    index = json.load(open(os.path.join(out, "model.safetensors.index.json")))
    print("[complete] output files:", sorted(os.listdir(out)))
    print("[complete] w shape:", tuple(got["w"].shape), "equal:", torch.equal(got["w"], w))
    print("[complete] b shape:", tuple(got["b"].shape))
    print("[complete] index:", json.dumps(index, sort_keys=True))

    # Missing-shard case: keep only shard 0.
    inp2 = os.path.join(root, "model_missing")
    out2 = os.path.join(root, "consolidated_missing")
    os.makedirs(inp2)
    os.makedirs(out2)
    save_file(
        shard0,
        os.path.join(inp2, "shard-00001-model-00001-of-00001.safetensors"),
        metadata=meta0,
    )
    try:
        consolidate_safetensors_files(inp2, out2, {"w": 1, "b": 1}, num_threads=1)
        got2 = load_file(os.path.join(out2, "model-00001-of-00001.safetensors"))
        print(
            "[missing shard] no error; w shape:",
            tuple(got2["w"].shape),
            "equal original:",
            torch.equal(got2["w"], w),
            "equals left half:",
            torch.equal(got2["w"], w[:, :2]),
        )
    except Exception as exc:  # pragma: no cover - documented alternative behavior
        print("[missing shard] raised:", type(exc).__name__, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

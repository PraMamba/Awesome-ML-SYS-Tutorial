#!/usr/bin/env python3
"""Pure-CPU simulation of VeOmni's greedy first-fit token packing.

This script does NOT measure GPU throughput or memory. It re-implements the
control flow of ``DynBszBuffer.get_samples`` / ``TextBatchingStrategy`` /
``DynamicBatchSizeDataLoader`` in ``veomni/data/dynamic_batching.py`` at
commit e25c72f7c31ad7c315ff3a7ac628e75e50d3105f, on synthetic sequence
lengths. Everything printed here is a *simulation* number that can be
reproduced on CPU.

Caveats:
- The synthetic length pools are arbitrary; they are not VeOmni's datasets.
- ``get_samples`` stops at ``cum_seq_len >= budget`` and has a ``force=True``
  branch that takes the first sample even when it alone exceeds the budget.
  The simulation keeps that branch, so some batches exceed the budget.
- The real ``TextBatchingStrategy`` uses ``attention_mask.sum()`` as the
  length; here each sample is represented by a single integer length.

Run: python3 packing_sim.py
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Sample:
    length: int


def get_samples(buffer: List[Sample], budget: int) -> Tuple[List[Sample], List[Sample]]:
    """Mirror ``DynBszBuffer.get_samples`` + ``flush`` (dynamic_batching.py:55-92).

    Scan the buffer in order. Take a sample when it fits in the remaining
    budget, or when it is the first picked sample (``force=True``). Stop as
    soon as the accumulated length reaches the budget. Unpicked samples stay
    in the buffer for the next batch.
    """
    cum = 0
    picked: List[Sample] = []
    remaining: List[Sample] = []
    for sample in buffer:
        if cum < budget and ((cum == 0) or (sample.length <= budget - cum)):
            cum += sample.length
            picked.append(sample)
        else:
            remaining.append(sample)
    return picked, remaining


def simulate_loader(lengths: List[int], budget: int, buffer_size: int) -> List[List[int]]:
    """Replay ``batch_data_generator`` + ``is_ready_for_micro_batch``.

    The loader pulls one upstream item at a time; a micro batch is emitted when
    the buffer holds at least ``buffer_size`` samples AND at least ``budget``
    tokens. After each emitted batch the unpicked samples stay buffered.
    """
    queue = list(lengths)
    buf: List[Sample] = []
    batches: List[List[int]] = []
    while True:
        while len(buf) >= buffer_size and sum(s.length for s in buf) >= budget:
            picked, buf = get_samples(buf, budget)
            batches.append([s.length for s in picked])
        if not queue:
            break
        buf.append(Sample(queue.pop(0)))
    while buf:  # drop_last=False drain of the tail
        picked, buf = get_samples(buf, budget)
        batches.append([s.length for s in picked])
    return batches


def best_fit_decreasing(lengths: List[int], budget: int) -> List[List[int]]:
    """Offline comparison: sort descending, first-fit into capacity-``budget`` bins."""
    bins: List[List[int]] = []
    for length in sorted(lengths, reverse=True):
        for b in bins:
            if sum(b) + length <= budget:
                b.append(length)
                break
        else:
            bins.append([length])
    return bins


def pct(num: float, den: float) -> str:
    return f"{100.0 * num / den:.1f}%"


def report_pool(name: str, lengths: List[int], budgets=(4096, 8192), buffers=(200, 500)) -> None:
    print(f"\n--- pool: {name} (n={len(lengths)}, avg={sum(lengths) / len(lengths):.0f}) ---")
    for budget in budgets:
        for buf in buffers:
            batches = simulate_loader(lengths, budget, buf)
            total_tokens = sum(sum(b) for b in batches)
            over = sum(1 for b in batches if sum(b) > budget)
            single = sum(1 for b in batches if len(b) == 1)
            # "fill ratio" against the nominal budget; >100% means forced overflow.
            print(
                f"budget={budget:5d} buffer={buf:3d}: batches={len(batches):4d}, "
                f"single_sample={single:4d}, over_budget={over:4d}, "
                f"avg_tokens={total_tokens / len(batches):6.0f}, "
                f"fill_vs_budget={pct(total_tokens, len(batches) * budget):>6}"
            )
    # Offline FFD on one window of 1000 samples, for orientation only.
    # Samples longer than the budget would each form their own bin, so the
    # comparison is only meaningful when max(length) <= budget.
    window = lengths[:1000]
    if max(window) <= budgets[0]:
        bins = best_fit_decreasing(window, budgets[0])
        print(
            f"offline FFD (window=1000, budget={budgets[0]}): bins={len(bins)}, "
            f"utilization={pct(sum(window), len(bins) * budgets[0])} (not the loader)"
        )


def main() -> None:
    print("== 1. Fixed-sample padding waste (illustrative) ==")
    rng = random.Random(20260103)
    fixed_pool = [rng.randint(256, 2048) for _ in range(2000)]
    fixed_bs, max_seq_len = 4, 2048
    valid = sum(fixed_pool)
    slots = len(fixed_pool) * max_seq_len
    print(
        f"fixed bs={fixed_bs}, max_seq_len={max_seq_len}: "
        f"avg_valid_len={valid / len(fixed_pool):.0f}, padded_slots={slots}, "
        f"utilization={pct(valid, slots)}"
    )

    print("\n== 2. Greedy first-fit on synthetic pools ==")
    uniform_small = [random.Random(7).randint(256, 2048) for _ in range(6000)]
    # Rebuild with one generator so the sequence is deterministic.
    gen = random.Random(7)
    uniform_small = [gen.randint(256, 2048) for _ in range(6000)]
    report_pool("uniform [256, 2048]", uniform_small)
    gen = random.Random(11)
    uniform_wide = [gen.randint(128, 8192) for _ in range(6000)]
    report_pool("uniform [128, 8192]", uniform_wide)

    print("\n== 3. Batch warmup schedule (matches get_cur_token_micro_bsz) ==")
    token_micro_bsz, init, warmup_steps = 8192, 200, 100
    for step in (0, 10, 25, 50, 75, 100, 150):
        cur = (
            (token_micro_bsz - init) * step // warmup_steps + init
            if step <= warmup_steps
            else token_micro_bsz
        )
        print(f"step={step:3d} -> token_budget={cur}")

    print("\n== 4. Ulysses padding overhead on packed sequences ==")
    for seq_len, sp in ((1000, 4), (1002, 4), (8192, 8), (8193, 8)):
        chunk = (seq_len + sp - 1) // sp
        padded = chunk * sp
        print(
            f"seq_len={seq_len:5d}, sp={sp}: chunk={chunk}, padded={padded}, "
            f"pad_tokens={padded - seq_len}, overhead={pct(padded - seq_len, padded)}"
        )


if __name__ == "__main__":
    main()

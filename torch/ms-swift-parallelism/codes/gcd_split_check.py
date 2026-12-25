#!/usr/bin/env python3
"""Pure-CPU arithmetic check for ms-swift's SP/RP (Ulysses/Ring) split.

Re-implements the two formulas from
``swift/sequence_parallel/ulysses.py`` at commit
637e8daff7fa787fed005c00e3bd8446758eea77:

    sp_world_size = math.gcd(num_heads, world_size)      # ulysses.py:731
    rp_world_size = world_size // sp_world_size          # ulysses.py:736
    zigzag chunks per sample = 2 * rp_world_size         # ulysses.py:569
    pad multiple (rp > 1) = world_size * 2               # ulysses.py:463-466

No GPU, no distributed init. Run: python3 gcd_split_check.py
"""

from __future__ import annotations

import math


def split_table(num_heads: int, sizes):
    rows = []
    for world in sizes:
        sp = math.gcd(num_heads, world)
        rp = world // sp
        pad_to = world * 2 if rp > 1 else sp
        rows.append((world, sp, rp, pad_to, 2 * rp * sp))
    return rows


def zigzag_assignment(seq_chunks: int, rp: int):
    """Mirror SequenceParallel._split_packed (ulysses.py:558-574)."""
    chunks = list(range(seq_chunks))
    out = {}
    for rank in range(rp):
        out[rank] = [chunks[rank], chunks[2 * rp - 1 - rank]]
    return out


def causal_step_plan(rp: int):
    """Summarize the ring schedule in zigzag_ring_flash_attn_varlen_forward.

    For each ring step and rank, report which query/key block pairing is used
    (step 0: q vs local kv, causal; step <= rank: q vs kv front half, noncausal;
    step > rank: q tail half vs kv, noncausal).
    """
    plan = {}
    for rank in range(rp):
        ops = []
        for step in range(rp):
            if step == 0:
                ops.append("q_all x kv_local(causal)")
            elif step <= rank:
                ops.append("q_all x kv_front(noncausal)")
            else:
                ops.append("q_tail x kv_all(noncausal)")
        plan[rank] = ops
    return plan


def main():
    print("== 1. GCD decomposition (num_heads=32) ==")
    print("world | sp | rp | pad_multiple | seq_chunks(2*rp*sp)")
    for row in split_table(32, [7, 8, 12, 16, 24, 32, 48]):
        print(f"{row[0]:5d} | {row[1]:2d} | {row[2]:2d} | {row[3]:12d} | {row[4]:5d}")

    print("\n== 2. GQA caveat: current code reads num_key_value_heads first ==")
    print("model config              | num_q | num_kv | W=8 -> sp/rp | W=24 -> sp/rp")
    for name, q, kv in [
        ("MHA (num_kv == num_q)", 32, 32),
        ("GQA 8:1", 32, 4),
        ("GQA 16:1", 32, 2),
    ]:
        sp8, rp8 = math.gcd(kv, 8), 8 // math.gcd(kv, 8)
        sp24, rp24 = math.gcd(kv, 24), 24 // math.gcd(kv, 24)
        print(f"{name:25s} | {q:5d} | {kv:6d} | {sp8}/{rp8}          | {sp24}/{rp24}")

    print("\n== 3. Zigzag assignment (rp=4, 8 chunks) ==")
    for rank, chunks in zigzag_assignment(8, 4).items():
        print(f"rank {rank}: {chunks}")

    print("\n== 4. Ring step plan (rp=4) ==")
    for rank, ops in causal_step_plan(4).items():
        print(f"rank {rank}: " + " ; ".join(f"step{i}:{op}" for i, op in enumerate(ops)))

    print("\n== 5. Padding multiple vs per-rank token layout ==")
    for world, rp in ((8, 1), (8, 2), (8, 4), (8, 8), (7, 7)):
        assert world % rp == 0, f"rp={rp} must divide world={world}"
        sp = world // rp
        assert sp * rp == world
        pad_mult = world * 2 if rp > 1 else sp
        if rp == 1:
            print(
                f"W={world}, sp={sp}, rp={rp}: pad_to={pad_mult} (pure Ulysses: "
                f"no zigzag, each rank gets 1 contiguous slice of length S_pad/{world})"
            )
        else:
            print(
                f"W={world}, sp={sp}, rp={rp}: pad_to={pad_mult} (2*rp={2 * rp} zigzag chunks "
                f"of length S_pad/{2 * rp} -> 2 chunks/rp_rank -> split by sp={sp} -> "
                f"S_pad/{world} tokens/rank)"
            )


if __name__ == "__main__":
    main()

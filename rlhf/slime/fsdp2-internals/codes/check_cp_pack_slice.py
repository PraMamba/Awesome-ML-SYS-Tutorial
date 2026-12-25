#!/usr/bin/env python3
"""Reproduce slime a1057307 CP padding + unpack slice arithmetic on CPU.

No torch / no distributed init. The formulas are copied from:
  - slime/backends/fsdp_utils/data_packing.py:43-99   (pack_sequences)
  - slime/backends/fsdp_utils/data_packing.py:165-185 (pad_packed_sequence_with_cp)
  - slime/backends/fsdp_utils/data_packing.py:121-143 (unpack_sequences)
at commit a10573072f80dd8b2dc74ad2e26f57623e4774e7.

Purpose: check how `unpack_sequences` slices response-only log_probs when a
pack contains several sequences and CP padding is present.
"""

from __future__ import annotations


def pack_sequences(seq_lengths: list[int], response_lengths: list[int]) -> dict:
    tokens: list[int] = []
    cu_seqlens = [0]
    for i, n in enumerate(seq_lengths):
        # token ids are 1-based here so trailing zeros unambiguously mean padding
        tokens.extend(range(1, n + 1))
        cu_seqlens.append(cu_seqlens[-1] + n)
    return {
        "tokens": tokens,
        "cu_seqlens": cu_seqlens,
        "response_lengths": list(response_lengths),
    }


def pad_packed_sequence_with_cp(packed: dict, cp_size: int) -> dict:
    seq_length = len(packed["tokens"])
    remainder = seq_length % cp_size
    pad_length = (cp_size - remainder) % cp_size
    if pad_length > 0:
        packed["tokens"] = packed["tokens"] + [0] * pad_length
        packed["cu_seqlens"][-1] += pad_length
    packed["pad_length"] = pad_length
    return packed


def expected_response_logprob_slice(original_end: int, response_length: int) -> tuple[int, int]:
    """Original (unpadded) response tokens end at original_end-1; logprob index is token-1."""
    return original_end - 1 - response_length, original_end - 1


def unpack_logprob_slice(packed: dict, i: int) -> tuple[int, int]:
    """The exact slice expression from unpack_sequences at data_packing.py:139-143."""
    end_idx = packed["cu_seqlens"][i + 1]
    pad_length = packed["pad_length"]
    response_length = packed["response_lengths"][i]
    return end_idx - 1 - response_length - pad_length, end_idx - 1 - pad_length


def apply_python_slice(value_len: int, start: int, end: int) -> list[int]:
    """List slicing under Python's negative-index semantics, for length check only."""
    data = list(range(value_len))
    return data[start:end]


def run_case(name: str, seq_lengths: list[int], response_lengths: list[int], cp_size: int) -> None:
    print(f"== {name}: seq_lengths={seq_lengths}, response_lengths={response_lengths}, cp_size={cp_size}")
    packed = pack_sequences(seq_lengths, response_lengths)
    original_ends = list(packed["cu_seqlens"][1:])
    print(f"  packed: tokens={len(packed['tokens'])}, cu_seqlens={packed['cu_seqlens']}")
    padded = pad_packed_sequence_with_cp(packed, cp_size)
    padded_len = len(padded["tokens"])
    print(
        f"  padded: tokens={padded_len}, pad_length={padded['pad_length']}, "
        f"cu_seqlens={padded['cu_seqlens']}"
    )
    print(f"  log_probs tensor length (padded_len-1) = {padded_len - 1}")
    for i, (orig_end, resp) in enumerate(zip(original_ends, response_lengths)):
        exp = expected_response_logprob_slice(orig_end, resp)
        got = unpack_logprob_slice(padded, i)
        got_values = apply_python_slice(padded_len - 1, *got)
        ok = got == exp
        print(
            f"  seq{i}: expected_slice={exp}, unpack_slice={got}, "
            f"python_effective_indices={got_values}, match={ok}"
        )
    print()


def main() -> None:
    # Case A: the example used in the article: 3 sequences, total 13, cp=4 -> pad 3.
    run_case("A multi-sequence + padding (article example)", [5, 5, 3], [2, 2, 2], 4)

    # Case B: single sequence + padding: the only sequence is the last one, so
    # the unpadded formula happens to be correct.
    run_case("B single sequence + padding", [13], [0], 4)  # no response tokens; slice is empty either way

    # Case C: single sequence with response tokens, total 13, cp=4 -> pad 3.
    # response tokens are the last 5 tokens (original positions 8..12); logprob
    # indices are 7..11 -> expected [7:12].  unpack gives [13-1-5-3 : 13-1-3] = [4:9]
    # before padding?  After padding end_idx=16: [16-1-5-3 : 16-1-3] = [7:12].
    run_case("C single sequence + response tokens + padding", [13], [5], 4)

    # Case D: 2 sequences, total divisible by cp -> pad 0; the shared formula is correct.
    run_case("D multi-sequence, no padding", [5, 7], [2, 3], 4)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""纯 CPU 的 selected-token logprob 漂移算例。

目的不是复现某个框架的数值，而是把正文里的几组口径算出来：
1. 同一批 logits、同一组 token，只改 fp32 累加顺序，dlogp 的量级；
2. 把 logits 压到 bf16 再上转回 fp32，dlogp 的 mean/p95/p99/max 与
   ratio0 / approx_kl0 / clipfrac0；
3. 人为让 5% 位置的 token id 错位，模拟 mask/tokenizer 类逻辑错误，
   看聚合指标与尾部分位数分别如何反应；
4. Megatron `expected_rel_bound` 公式（k * C^(L+1-l) * eps）在 L=32 时
   随层深变化的理论相对上界。

运行：
    python3 codes/dlogp_ledger.py
只依赖 numpy / torch CPU，不需要 GPU。
"""

from __future__ import annotations

import math
from typing import Iterable

import torch


def selected_logprobs(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """最直接的参考实现：fp32 log_softmax 后 gather 选中 token。"""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return torch.gather(log_probs, dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)


def selected_logprobs_reversed_sum(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """只改变 logsumexp 的 fp32 累加顺序（从后往前逐列累加）。"""
    x = logits.float()
    m = x.max(dim=-1, keepdim=True).values
    exp = torch.exp(x - m)
    acc = torch.zeros_like(exp[:, 0])
    for v in range(exp.shape[-1] - 1, -1, -1):
        acc = acc + exp[:, v]
    log_probs = (x - m) - acc.log().unsqueeze(-1)
    return torch.gather(log_probs, dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)


def mixture_metrics(dlogp: torch.Tensor, clip_eps: float = 0.2) -> dict[str, float]:
    """按 WS2 的口径计算 dlogp 的聚合与尾部分位数。"""
    d = dlogp.double()
    ratio = torch.exp(d)
    approx_kl = (ratio - 1.0 - d).mean().item()
    clipfrac = ((ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)).double().mean().item()
    abs_sorted = sorted(d.abs().tolist())

    def percentile(q: float) -> float:
        if not abs_sorted:
            return 0.0
        idx = min(len(abs_sorted) - 1, int(len(abs_sorted) * q))
        return abs_sorted[idx]

    return {
        "mean_abs": sum(abs_sorted) / len(abs_sorted),
        "p95_abs": percentile(0.95),
        "p99_abs": percentile(0.99),
        "max_abs": abs_sorted[-1],
        "ratio0_max": ratio.max().item(),
        "approx_kl0": approx_kl,
        "clipfrac0": clipfrac,
    }


def fmt_metrics(name: str, m: dict[str, float]) -> str:
    return (
        f"{name:<28} mean={m['mean_abs']:.3e}  p95={m['p95_abs']:.3e}  "
        f"p99={m['p99_abs']:.3e}  max={m['max_abs']:.3e}  "
        f"max_ratio0={m['ratio0_max']:.3f}  approx_kl0={m['approx_kl0']:.3e}  "
        f"clipfrac0={m['clipfrac0']:.3f}"
    )


def bound_rows(layers: Iterable[int], L: int = 32, C: float = 1.03, k: float = 4.0) -> list[str]:
    eps = {
        "fp32": torch.finfo(torch.float32).eps,
        "bf16": torch.finfo(torch.bfloat16).eps,
    }
    rows = []
    for l in layers:
        depth = max(L + 1 - l, 0)
        rows.append(
            f"l={l:<2} depth={depth:<2} " + "  ".join(
                f"{name}_bound={k * (C ** depth) * e:.3e}" for name, e in eps.items()
            )
        )
    return rows


def main() -> None:
    torch.manual_seed(20261222)
    num_tokens, vocab = 256, 4096
    logits = torch.randn(num_tokens, vocab) * 2.0
    tokens = torch.randint(0, vocab, (num_tokens,))

    ref = selected_logprobs(logits, tokens)
    reordered = selected_logprobs_reversed_sum(logits, tokens)
    bf16_rounded = selected_logprobs(logits.to(torch.bfloat16).float(), tokens)

    # 5% 的选中 token 被错位成下一个 token；另 95% 与参考完全一致。
    order = torch.randperm(num_tokens)
    shifted = tokens.clone()
    bad = order[: num_tokens // 20]
    shifted[bad] = (shifted[bad] + 1) % vocab
    mask_drift = selected_logprobs(logits, shifted)

    # 只错位 1%（256 个位置里 2 个），用来看均值怎么被尾部分布稀释。
    shifted_1pct = tokens.clone()
    bad_1pct = order[: max(1, num_tokens // 100)]
    shifted_1pct[bad_1pct] = (shifted_1pct[bad_1pct] + 1) % vocab
    mask_drift_1pct = selected_logprobs(logits, shifted_1pct)

    print("# 1) 参考实现与 fp32 累加顺序变化的 dlogp")
    print(fmt_metrics("fp32 reference vs reversed-sum", mixture_metrics(ref - reordered)))
    print()
    print("# 2) logits 经 bf16 表示再上转回 fp32 的 dlogp")
    print(fmt_metrics("fp32 reference vs bf16 logits", mixture_metrics(ref - bf16_rounded)))
    print()
    print("# 3) 5% 选中 token 错位（mask/tokenizer 类逻辑错误）的 dlogp")
    print(fmt_metrics("fp32 reference vs shifted ids", mixture_metrics(ref - mask_drift)))
    print()
    print("# 3b) 1% 选中 token 错位：均值被稀释，分位数和 max 仍然报警")
    print(fmt_metrics("fp32 reference vs 1% shifted", mixture_metrics(ref - mask_drift_1pct)))
    print()
    print("# 4) 注意：第 3 组里 95% 位置的 dlogp 恰好为 0，均值因此被稀释")
    print(f"exact-zero positions: {(mask_drift == ref).sum().item()}/{num_tokens}")
    print()
    print("# 5) ratio0 = exp(dlogp) 的小量近似")
    for x in (1e-3, 1e-2, 0.1):
        print(f"dlogp={x:<6} ratio0={math.exp(x):.6f}  ratio0-1={math.exp(x) - 1:.6f}")
    print()
    print("# 6) Megatron expected_rel_bound(L=32, C=1.03, k=4)")
    for row in bound_rows((1, 16, 32)):
        print(row)
    print()
    print("# 7) 容差与 fp32 机器 epsilon 的倍数")
    fp32_eps = torch.finfo(torch.float32).eps
    for atol in (2e-6, 1e-5, 1e-4, 1e-3):
        print(f"atol={atol:.0e} ~= {atol / fp32_eps:.1f} * eps_fp32")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unsloth 文章用的单卡 QLoRA 账本（纯 CPU，无第三方依赖）。

用途：复算 torch/unsloth/readme.md 第一节和第四节引用的数量级，避免把
「作者报告」与「本文估算」混在一起。所有参数都显式写在 ASSUMPTIONS 里，
改一个数字就能重新看量级。

运行：
    python3 codes/qlora_ledger.py
    python3 codes/qlora_ledger.py --json /tmp/unsloth_ledger.json

注意：这是纸面账本，不是 GPU 实测，也不代表任何具体模型的精确显存。
"""

import argparse
import json

# 1 GB = 1e9 bytes；若按 GiB 读，数值会小约 7%。
GB = 1_000_000_000
MB = 1_000_000

# ---- 可改假设 ---------------------------------------------------------------
ASSUMPTIONS = {
    # Llama-2-7B 级模型；实际 Llama-2-7B 约 6.74B 参数，这里取整到 6.74B
    "params": 6.74e9,
    "hidden": 4096,
    "intermediate": 11008,
    "layers": 32,
    "seq_len": 2048,
    # 常见词表；另算 128K / 256K 的大词表场景
    "vocab": 32000,
    "vocab_large": (128000, 256000),
    "lora_rank": 16,
    "lora_targets_per_layer": 7,
    "lora_dtype_bytes": 2,  # bf16
    "optimizer_bytes_per_param": 8,  # fp32 AdamW: m + v
    # 6.74B 总参数里含 input embedding + lm_head（32K 词表）共 262M；
    # 假设这两个模块被 skip 量化、保持 bf16，因此 NF4 只作用在剩余 6.478B 上。
    "embedding_params": 2 * 32000 * 4096,
    "dtype_bytes": 2,  # bf16
    # bnb NF4 常见 blocksize=64, double quant 的二级 blocksize=256
    "nf4_bits_per_param": 4,
    "nf4_blocksize": 64,
    "double_quant_absmax_bits": 8,
    "double_quant_second_level_blocksize": 256,
    "double_quant_second_level_bits": 32,
    # H100 SXM 量级参数（仅用于量级判断，不是本文实测）
    "hbm_tbps": 3.35,
    "bf16_tflops": 989.0,
    # 元素级 SwiGLU 融合：每元素一次 sigmoid + 两次乘法，粗算 FLOPs
    "elementwise_flops_per_elem": 5.0,
    "elementwise_bytes_per_elem_fused": 6.0,  # 读 e,g (bf16) 写 h (bf16)
    "elementwise_bytes_per_elem_unfused": 12.0,  # 两次 kernel 各读 2 写 1
}


def nf4_bytes(params, a):
    weights = params * (a["nf4_bits_per_param"] / 8)
    n_absmax = params / a["nf4_blocksize"]
    absmax = n_absmax * (a["double_quant_absmax_bits"] / 8)
    n_level2 = n_absmax / a["double_quant_second_level_blocksize"]
    level2 = n_level2 * (a["double_quant_second_level_bits"] / 8)
    return weights, absmax + level2


def memory_ledger(a):
    P = a["params"]
    emb_params = a["embedding_params"]
    quantized_params = P - emb_params
    weights, dq_overhead = nf4_bytes(quantized_params, a)
    full_bf16 = P * a["dtype_bytes"]
    lora_params = (
        a["layers"] * a["lora_targets_per_layer"] * a["hidden"] * a["lora_rank"] * 2
    )
    lora_bytes = lora_params * a["lora_dtype_bytes"]
    grads = lora_bytes
    optim = lora_params * a["optimizer_bytes_per_param"]
    # 最大单个线性层：gate/up (h -> inter) 或 down (inter -> h)
    dequant_buf = a["hidden"] * a["intermediate"] * a["dtype_bytes"]
    emb = emb_params * a["dtype_bytes"]
    logits = a["seq_len"] * a["vocab"] * a["dtype_bytes"]

    # 每层粗略要保存的激活（bf16，不含 attention 的 T×T 矩阵，假设 FA/SDPA 不物化）
    T, h, m = a["seq_len"], a["hidden"], a["intermediate"]
    per_layer = {
        "hidden 残差流": T * h * a["dtype_bytes"],
        "QKV 投影": T * 3 * h * a["dtype_bytes"],
        "MLP gate/up": T * 2 * m * a["dtype_bytes"],
        "SwiGLU 输出": T * m * a["dtype_bytes"],
        "attention 输出": T * h * a["dtype_bytes"],
        "两次 norm 输出": 2 * T * h * a["dtype_bytes"],
    }
    k = a["layers"]
    all_act = k * sum(per_layer.values())
    one_layer = sum(per_layer.values())

    fixed = weights + dq_overhead + emb + lora_bytes + grads + optim + dequant_buf
    fixed_no_grad = weights + dq_overhead + emb + lora_bytes + optim + dequant_buf
    return {
        "weights": weights,
        "dq_overhead": dq_overhead,
        "base_total": weights + dq_overhead,
        "quantized_params": quantized_params,
        "emb_params": emb_params,
        "full_bf16": full_bf16,
        "lora_params_m": lora_params / 1e6,
        "lora_bytes": lora_bytes,
        "grads": grads,
        "optim": optim,
        "dequant_buf": dequant_buf,
        "emb": emb,
        "logits": logits,
        "per_layer_act": per_layer,
        "one_layer_act": one_layer,
        "all_layer_act": all_act,
        "fixed": fixed,
        "fixed_no_grad": fixed_no_grad,
        "total_no_gc": fixed + all_act + logits,
        "total_gc": fixed + one_layer + logits,
    }


def bandwidth_ledger(a):
    """把「kernel 快 = 少搬字节」和「4-bit = 省显存但要反量化」量化一下。"""
    ridge = a["bf16_tflops"] * 1e12 / (a["hbm_tbps"] * 1e12)  # FLOP / byte
    T, h, m = a["seq_len"], a["hidden"], a["intermediate"]
    n_elems = T * m  # 一个 SwiGLU 层的元素数
    flops = n_elems * a["elementwise_flops_per_elem"]
    fused_bytes = n_elems * a["elementwise_bytes_per_elem_fused"]
    unfused_bytes = n_elems * a["elementwise_bytes_per_elem_unfused"]
    ai_fused = flops / fused_bytes
    # 一个 gate/up 矩阵乘：权重 4096×11008
    w_elems = h * m
    gemm_flops = 2 * T * h * m
    bf16_weight_read = w_elems * 2
    nf4_weight_read = w_elems * 0.5
    dequant_write = w_elems * 2
    dequant_read = w_elems * 2
    bw = a["hbm_tbps"] * 1e12
    return {
        "ridge": ridge,
        "swiglu_elems": n_elems,
        "swiglu_flops": flops,
        "swiglu_fused_bytes": fused_bytes,
        "swiglu_unfused_bytes": unfused_bytes,
        "swiglu_ai": ai_fused,
        "swiglu_fused_us": fused_bytes / bw * 1e6,
        "swiglu_unfused_us": unfused_bytes / bw * 1e6,
        "gemm_flops": gemm_flops,
        "gemm_us_at_peak": gemm_flops / (a["bf16_tflops"] * 1e12) * 1e6,
        "bf16_weight_us": bf16_weight_read / bw * 1e6,
        "nf4_dequant_us": (nf4_weight_read + dequant_write + dequant_read) / bw * 1e6,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    m = memory_ledger(ASSUMPTIONS)
    b = bandwidth_ledger(ASSUMPTIONS)
    a = ASSUMPTIONS

    print("== 假设 ==")
    for k in (
        "params",
        "hidden",
        "intermediate",
        "layers",
        "seq_len",
        "vocab",
        "lora_rank",
        "lora_targets_per_layer",
        "hbm_tbps",
        "bf16_tflops",
    ):
        print(f"  {k}: {a[k]}")

    print("\n== QLoRA 固定显存账（GB = 1e9 bytes）==")
    rows = [
        ("NF4 基座权重 (6.478B, 不含 embedding)", m["weights"]),
        ("NF4 double-quant absmax", m["dq_overhead"]),
        ("NF4 基座小计", m["base_total"]),
        ("embedding + lm_head (bf16, 32K vocab)", m["emb"]),
        ("LoRA A/B (rank 16, 7 targets, 32 层)", m["lora_bytes"]),
        ("LoRA 梯度 (bf16)", m["grads"]),
        ("AdamW fp32 状态 (m+v)", m["optim"]),
        ("单层反量化缓冲 (4096×11008 bf16)", m["dequant_buf"]),
        ("logits (2048×32K bf16)", m["logits"]),
    ]
    for name, val in rows:
        print(f"  {name:<44s} {val/GB:7.3f} GB")
    print(f"  对照：全量 bf16 基座权重            {m['full_bf16']/GB:7.3f} GB")
    print(f"  LoRA 参数量                          {m['lora_params_m']:7.2f} M")

    print("\n== 激活与总量估算 ==")
    for name, val in m["per_layer_act"].items():
        print(f"  {name:<44s} {val/MB:7.1f} MB/层")
    print(f"  单层合计                                 {m['one_layer_act']/MB:7.1f} MB")
    print(f"  32 层合计（无 checkpoint）               {m['all_layer_act']/GB:7.3f} GB")
    print(f"  固定项合计（不含激活与 logits）          {m['fixed']/GB:7.3f} GB")
    print(f"  无 GC 总计（粗估）                       {m['total_no_gc']/GB:7.3f} GB")
    print(f"  有 GC 总计（粗估）                       {m['total_gc']/GB:7.3f} GB")

    print("\n== 带宽账（H100 量级，仅数量级）==")
    print(f"  bf16 算力/带宽脊点                       {b['ridge']:7.1f} FLOP/byte")
    print(f"  SwiGLU 一个层元素数                      {b['swiglu_elems']/1e6:7.2f} M")
    print(f"  SwiGLU 融合 kernel 访存                  {b['swiglu_fused_bytes']/MB:7.1f} MB"
          f" -> {b['swiglu_fused_us']:6.1f} us")
    print(f"  SwiGLU 非融合两步访存                    {b['swiglu_unfused_bytes']/MB:7.1f} MB"
          f" -> {b['swiglu_unfused_us']:6.1f} us")
    print(f"  SwiGLU 算术强度                          {b['swiglu_ai']:7.2f} FLOP/byte")
    print(f"  gate/up GEMM (T=2048) 峰值算力时间       {b['gemm_us_at_peak']:7.1f} us")
    print(f"  同一 GEMM 读 bf16 权重                   {b['bf16_weight_us']:7.1f} us")
    print(f"  同一 GEMM 的 NF4 读 + 反量化写读          {b['nf4_dequant_us']:7.1f} us")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"assumptions": a, "memory": m, "bandwidth": b}, f,
                      ensure_ascii=False, indent=2)
        print(f"\nJSON 写入 {args.json}")


if __name__ == "__main__":
    main()

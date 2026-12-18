"""Compile, verify numerical accuracy, and benchmark Agent-generated quantized fused ops
(FusedAddRmsNormDynamicQuant & FusedSwiGluDynamicQuant) against official CANN W8A8 fused
DeepSeek-V3 layers on Ascend 910B2C.

Run on 910B:
  # 4-card EP slice (E_local=16, topk=2 -> realistic multi-card per-card load where fusion shines!)
  python -u npubench_deepseek_gen/benchmark_agent_fused_w8a8_layer.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench \
    --batch 16 --seq-kv 2048 --num-experts 16 --topk-experts 2

  # Single-card full E=64, topk=8
  python -u npubench_deepseek_gen/benchmark_agent_fused_w8a8_layer.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench \
    --batch 16 --seq-kv 2048 --num-experts 64 --topk-experts 8 --skip-compile
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FUSED_OPS = ['FusedAddRmsNormDynamicQuant', 'FusedSwiGluDynamicQuant']


def tail_file(path: str, max_lines: int = 60) -> str:
    p = Path(path)
    if not p.is_file():
        return f'(log file not found: {path})'
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    return '\n'.join(lines[-max_lines:])


def load_so_module(so_path: str):
    spec = importlib.util.spec_from_file_location('kernel_gen_ops', so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_benchmark_worker(args):
    import ctypes
    # Load both custom opapi libraries with distinct DT_SONAMEs into RTLD_GLOBAL so glibc
    # never deduplicates the second libcust_opapi.so and RTLD_DEFAULT exposes BOTH aclnn* ops!
    if args.opapi_norm and Path(args.opapi_norm).is_file():
        ctypes.CDLL(args.opapi_norm, mode=ctypes.RTLD_GLOBAL)
    if args.opapi_swiglu and Path(args.opapi_swiglu).is_file():
        src_p = Path(args.opapi_swiglu)
        patched_p = src_p.parent / 'libcust_opap2.so'
        data = src_p.read_bytes().replace(b'libcust_opapi.so', b'libcust_opap2.so')
        patched_p.write_bytes(data)
        ctypes.CDLL(str(patched_p), mode=ctypes.RTLD_GLOBAL)

    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f'npu:{args.device}')
    dtype = torch.float16

    mod_fused = load_so_module(args.so_swiglu)
    agent_add_rmsnorm_quant = mod_fused.fused_add_rms_norm_dynamic_quant
    agent_swiglu_quant = mod_fused.fused_swi_glu_dynamic_quant

    def time_fn(fn, warmup=args.warmup, repeat=args.repeat):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.npu.synchronize(device)
        return (time.perf_counter() - t0) * 1e6 / repeat

    def capture_and_time_graph(fn, warmup=args.warmup, repeat=args.repeat):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(device)
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream(device=device)
        with torch.npu.stream(stream):
            for _ in range(2):
                fn()
        stream.synchronize()
        with torch.npu.graph(g, stream=stream):
            fn()
        torch.npu.synchronize(device)
        for _ in range(warmup):
            g.replay()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(repeat):
            g.replay()
        torch.npu.synchronize(device)
        return (time.perf_counter() - t0) * 1e6 / repeat

    B = args.batch
    S_kv = args.seq_kv
    H = 7168
    Q_rank = 1536
    KV_rank = 512
    Rope_dim = 64
    Num_heads = 128
    E = args.num_experts
    TopK = args.topk_experts
    Inter = 2048
    M_moe = B * TopK
    eps = 1e-6

    torch.manual_seed(42)
    hidden = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
    residual = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
    gamma1 = torch.ones(H, dtype=dtype, device=device)
    gamma_q = torch.ones(Q_rank, dtype=dtype, device=device)
    gamma2 = torch.ones(H, dtype=dtype, device=device)

    # ---------------- 1. Numerical Accuracy Verification ----------------
    print('\n[2/3] Verifying Numerical Accuracy of Agent Fused Quantized Kernels...', flush=True)
    # 1a. FusedAddRmsNormDynamicQuant vs Official Reference
    ref_r = hidden + residual
    ref_y, _ = torch_npu.npu_rms_norm(ref_r, gamma1, epsilon=eps)
    ref_yq, ref_sc = torch_npu.npu_dynamic_quant(ref_y)

    ag_yq, ag_sc, ag_r = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)
    r_max_abs = torch.abs(ref_r.float() - ag_r.float()).max().item()
    sc_rel = (torch.abs(ref_sc.float() - ag_sc.float()) / (torch.abs(ref_sc.float()) + 1e-7)).max().item()
    yq_deq_ref = ref_yq.float() * ref_sc.float().unsqueeze(-1)
    yq_deq_ag = ag_yq.float() * ag_sc.float().unsqueeze(-1)
    deq_rel = (torch.norm(yq_deq_ref - yq_deq_ag) / (torch.norm(yq_deq_ref) + 1e-7)).item()
    yq_int_max = torch.abs(ref_yq.int() - ag_yq.int()).max().item()
    print(
        f'  FusedAddRmsNormDynamicQuant [16, 7168]: r_max_abs={r_max_abs:.2e}, '
        f'scale_rel={sc_rel:.2e}, int8_max_diff={yq_int_max}, dequant_rel={deq_rel:.2e}',
        flush=True,
    )

    # 1b. FusedSwiGluDynamicQuant vs Official Reference
    x_swi = (torch.randn(M_moe, Inter * 2, dtype=torch.float32, device=device) * 0.5).to(dtype)
    ref_swi = torch_npu.npu_swiglu(x_swi, dim=-1)
    ref_sq, ref_ssc = torch_npu.npu_dynamic_quant(ref_swi)

    ag_sq, ag_ssc = agent_swiglu_quant(x_swi)
    ssc_rel = (torch.abs(ref_ssc.float() - ag_ssc.float()) / (torch.abs(ref_ssc.float()) + 1e-7)).max().item()
    sq_deq_ref = ref_sq.float() * ref_ssc.float().unsqueeze(-1)
    sq_deq_ag = ag_sq.float() * ag_ssc.float().unsqueeze(-1)
    sq_deq_rel = (torch.norm(sq_deq_ref - sq_deq_ag) / (torch.norm(sq_deq_ref) + 1e-7)).item()
    sq_int_max = torch.abs(ref_sq.int() - ag_sq.int()).max().item()
    print(
        f'  FusedSwiGluDynamicQuant     [{M_moe}, {Inter*2}]: '
        f'scale_rel={ssc_rel:.2e}, int8_max_diff={sq_int_max}, dequant_rel={sq_deq_rel:.2e}',
        flush=True,
    )

    # ---------------- 2. Standalone Op-Level Fusion Microbenchmark ----------------
    print('\n[3/3] Benchmarking Standalone Fusion Speedup & Full W8A8 DeepSeek-V3 Layer...', flush=True)
    has_add_rmsnorm = hasattr(torch_npu, 'npu_add_rms_norm')
    has_gating_topk = hasattr(torch_npu, 'npu_moe_gating_top_k_softmax')

    t_norm_unfused = time_fn(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_rms_norm(hidden + residual, gamma1, epsilon=eps)[0]))
    t_norm_off2 = time_fn(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_add_rms_norm(hidden, residual, gamma1, epsilon=eps)[0])) if has_add_rmsnorm else t_norm_unfused
    t_norm_agent = time_fn(lambda: agent_add_rmsnorm_quant(hidden, residual, gamma1, eps))

    x_sh = (torch.randn(B, Inter * 2, dtype=torch.float32, device=device) * 0.5).to(dtype)
    t_swi_sh_unfused = time_fn(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(x_sh, dim=-1)))
    t_swi_sh_agent = time_fn(lambda: agent_swiglu_quant(x_sh))

    t_swi_moe_unfused = time_fn(lambda: torch_npu.npu_dynamic_quant(torch_npu.npu_swiglu(x_swi, dim=-1)))
    t_swi_moe_agent = time_fn(lambda: agent_swiglu_quant(x_swi))

    print('\n=== Standalone Quantized Fusion Op Speedup (B=%d, M_moe=%d) ===' % (B, M_moe), flush=True)
    print(f'  Add+RmsNorm+DynQuant [16,7168]  | Unfused(3op)={t_norm_unfused:6.2f} us | OffFused(2op)={t_norm_off2:6.2f} us | AgentFused(1op)={t_norm_agent:6.2f} us ({t_norm_unfused/t_norm_agent:.2f}x vs 3op, {t_norm_off2/t_norm_agent:.2f}x vs 2op)', flush=True)
    print(f'  SwiGlu+DynQuant Shared [16,4096]| Unfused(2op)={t_swi_sh_unfused:6.2f} us | AgentFused(1op)={t_swi_sh_agent:6.2f} us ({t_swi_sh_unfused/t_swi_sh_agent:.2f}x)', flush=True)
    print(f'  SwiGlu+DynQuant MoE   [{M_moe:3d},4096]| Unfused(2op)={t_swi_moe_unfused:6.2f} us | AgentFused(1op)={t_swi_moe_agent:6.2f} us ({t_swi_moe_unfused/t_swi_moe_agent:.2f}x)', flush=True)

    # ---------------- 3. Full W8A8 DeepSeek-V3 Layer Comparison ----------------
    def make_w8(k_dim, n_dim):
        return (
            torch.randint(-64, 64, (k_dim, n_dim), dtype=torch.int8, device=device),
            torch.full((n_dim,), 0.01, dtype=torch.float32, device=device),
        )

    wq_a_i8, sq_a = make_w8(H, Q_rank)
    wq_b_i8, sq_b = make_w8(Q_rank, Num_heads * Rope_dim)
    wkv_a_i8, skv_a = make_w8(H, KV_rank + Rope_dim)
    wo_i8, so = make_w8(Num_heads * 128, H)
    w_router = (torch.randn(H, E, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    wsh13_i8, ssh13 = make_w8(H, Inter * 2)
    wsh2_i8, ssh2 = make_w8(Inter, H)

    wmoe13_i8 = torch.randint(-64, 64, (E, H, Inter * 2), dtype=torch.int8, device=device)
    smoe13 = torch.full((E, Inter * 2), 0.01, dtype=torch.float32, device=device)
    wmoe2_i8 = torch.randint(-64, 64, (E, Inter, H), dtype=torch.int8, device=device)
    smoe2 = torch.full((E, H), 0.01, dtype=torch.float32, device=device)

    q_nope_4d = (torch.randn(B, 1, Num_heads, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_nope_4d = (torch.randn(B, S_kv, 1, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_rope_4d = (torch.randn(B, S_kv, 1, Rope_dim, dtype=torch.float32, device=device) / math.sqrt(Rope_dim)).to(dtype)
    sparse_idx = torch.arange(S_kv, dtype=torch.int32, device=device).reshape(1, 1, 1, S_kv).expand(B, 1, 1, S_kv).contiguous()
    mla_scale = 1.0 / math.sqrt(KV_rank + Rope_dim)

    base_cnt = M_moe // E
    rem = M_moe % E
    counts_list = [base_cnt + (1 if i < rem else 0) for i in range(E)]
    group_list_int64 = torch.tensor(counts_list, dtype=torch.int64, device=device)
    token_ids = torch.arange(M_moe, dtype=torch.int64, device=device) // TopK

    # Mode 1: Unfused W8A8 Eager (baseline without any Add+Norm+Quant or SwiGlu+Quant fusion)
    def layer_unfused_w8a8():
        r1 = hidden + residual
        x1, _ = torch_npu.npu_rms_norm(r1, gamma1, epsilon=eps)
        x1_q, x1_sc = torch_npu.npu_dynamic_quant(x1)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)
        r2 = r1 + o_out
        x2, _ = torch_npu.npu_rms_norm(r2, gamma2, epsilon=eps)
        x2_q, x2_sc = torch_npu.npu_dynamic_quant(x2)

        logits = torch.matmul(x2, w_router)
        probs = torch.softmax(logits.float(), dim=-1)
        topk_w, _ = torch.topk(probs, TopK, dim=-1)
        topk_w = topk_w.to(dtype)

        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_act_q, sh_act_sc = torch_npu.npu_dynamic_quant(sh_act)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        moe_in_q = x2_q.index_select(0, token_ids)
        moe_in_sc = x2_sc.index_select(0, token_ids)
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        moe_act_q, moe_act_sc = torch_npu.npu_dynamic_quant(moe_act)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_combined = (gmm2.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # Mode 2: Agent Fused W8A8 (using Agent's FusedAddRmsNormDynamicQuant + FusedSwiGluDynamicQuant!)
    def layer_agent_fused_w8a8():
        x1_q, x1_sc, r1 = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)
        x2_q, x2_sc, r2 = agent_add_rmsnorm_quant(o_out, r1, gamma2, eps)

        # Router on r2 (or dequant x2; router takes FP16 hidden)
        logits = torch.matmul(r2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        # Shared MLP with Agent FusedSwiGluDynamicQuant!
        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act_q, sh_act_sc = agent_swiglu_quant(sh_gate_up)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        # Routed MoE with Agent FusedSwiGluDynamicQuant!
        moe_in_q = x2_q.index_select(0, token_ids)
        moe_in_sc = x2_sc.index_select(0, token_ids)
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act_q, moe_act_sc = agent_swiglu_quant(gmm1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_combined = (gmm2.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # Mode 4: Official CANN Fused W8A8
    def layer_official_fused_w8a8():
        x1, _, r1 = torch_npu.npu_add_rms_norm(hidden, residual, gamma1, epsilon=eps)
        x1_q, x1_sc = torch_npu.npu_dynamic_quant(x1)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)
        x2, _, r2 = torch_npu.npu_add_rms_norm(o_out, r1, gamma2, epsilon=eps)
        x2_q, x2_sc = torch_npu.npu_dynamic_quant(x2)

        logits = torch.matmul(x2, w_router)
        topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
        topk_w = topk_w.to(dtype)

        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_act_q, sh_act_sc = torch_npu.npu_dynamic_quant(sh_act)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        moe_in_q = x2_q.index_select(0, token_ids)
        moe_in_sc = x2_sc.index_select(0, token_ids)
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        moe_act_q, moe_act_sc = torch_npu.npu_dynamic_quant(moe_act)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_combined = (gmm2.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    rows = []
    t_unfused = time_fn(layer_unfused_w8a8)
    rows.append(('W8A8_Unfused_Eager', t_unfused))
    t_off_eager = time_fn(layer_official_fused_w8a8)
    rows.append(('W8A8_Official_Fused_Eager', t_off_eager))
    t_ag_eager = time_fn(layer_agent_fused_w8a8)
    rows.append(('W8A8_Agent_Fused_Eager', t_ag_eager))

    try:
        t_off_graph = capture_and_time_graph(layer_official_fused_w8a8)
        rows.append(('W8A8_Official_Fused_ACLGraph', t_off_graph))
    except Exception as e:
        print(f'Official ACLGraph skipped: {e}', flush=True)

    try:
        t_ag_graph = capture_and_time_graph(layer_agent_fused_w8a8)
        rows.append(('W8A8_Agent_Fused_ACLGraph', t_ag_graph))
    except Exception as e:
        print(f'Agent ACLGraph skipped: {e}', flush=True)

    print(f'\n=== Full W8A8 DeepSeek-V3 Layer Comparison (B={B}, KV={S_kv}, E_local={E}, topk={TopK}) ===', flush=True)
    print(f'{"Mode":<30} | {"Latency(us)":>12} | {"vs Unfused":>11} | {"vs OffFused":>12}', flush=True)
    print('-' * 76, flush=True)
    for name, us in rows:
        print(f'{name:<30} | {us:>12.2f} | {t_unfused/us:>10.2f}x | {t_off_eager/us:>11.2f}x', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npubench-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/npubench_agent_fused_w8a8'))
    parser.add_argument('--skip-compile', action='store_true')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seq-kv', type=int, default=2048)
    parser.add_argument('--num-experts', type=int, default=16)
    parser.add_argument('--topk-experts', type=int, default=2)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--so-norm', type=str, default='')
    parser.add_argument('--so-swiglu', type=str, default='')
    parser.add_argument('--opapi-norm', type=str, default='')
    parser.add_argument('--opapi-swiglu', type=str, default='')
    args = parser.parse_args()

    if args.worker:
        run_benchmark_worker(args)
        return 0

    npubench_dir = args.npubench_dir.resolve()
    script_dir = Path(__file__).resolve().parent
    fused_tasks_root = script_dir / 'fused_tasks'

    args.work_dir.mkdir(parents=True, exist_ok=True)
    cfg_name = '.agent_fused_w8a8_config.yaml'
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 2\n'
        f'eval:\n  verbose: False\n  gpu_devices: [{args.device}]\n'
        f'  num_perf_trials: 100\n  num_correct_trials: 1\n'
        f'  max_rel_error: 0.001\n  max_abs_error: 0.001\n'
        f'  timeout_perf: 120\n  timeout_precision: 300\n',
        encoding='utf-8',
    )

    old_cwd = os.getcwd()
    sys.path.insert(0, str(npubench_dir))
    os.chdir(npubench_dir)
    sys.argv = [sys.argv[0], '-config', cfg_name, '-test_mode', 'dynamic', '-template_mode', 'kernel_only']

    from framework.task_object import TaskObject
    from framework.batch_compile import batch_compile

    task_objs = {}
    task_list = []
    for op in FUSED_OPS:
        src_task = fused_tasks_root / 'level2' / 'Fusion' / op
        dst_task = args.work_dir / 'tasks' / 'level2' / 'Fusion' / op
        if not args.skip_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        task_objs[op] = t
        task_list.append(t)

    if not args.skip_compile:
        print('[1/3] Compiling Agent Fused Quantized Ascend C Ops...', flush=True)
        batch_compile(task_list)

    for op in FUSED_OPS:
        t = task_objs[op]
        ok = bool(t.check_compile_success()[0])
        print(f'  COMPILE {op:<30}: {"PASS" if ok else "FAIL"}', flush=True)
        if not ok:
            print(f'--- Compile log tail ({t.compile_log_path}) ---', flush=True)
            print(tail_file(t.compile_log_path, 60), flush=True)
            os.chdir(old_cwd)
            return 1

    os.chdir(old_cwd)

    # Combine custom OPP paths and LD_LIBRARY_PATH for BOTH fused ops in one worker process!
    opp_paths = []
    ld_paths = []
    so_paths = {}
    opapi_paths = {}
    for op in FUSED_OPS:
        t = task_objs[op]
        lib_path = t.find_custom_lib_path(t.src_path)
        if lib_path:
            opp_paths.append(lib_path)
            ld_paths.append(str(Path(lib_path) / 'op_api' / 'lib'))
            opapi_paths[op] = str((Path(lib_path) / 'op_api' / 'lib' / 'libcust_opapi.so').resolve())
        so_matches = sorted(Path(t.build_path).glob('kernel_gen_ops.*.so'))
        if not so_matches:
            raise RuntimeError(f'Missing kernel_gen_ops.*.so in {t.build_path}')
        so_paths[op] = str(so_matches[0].resolve())

    env = os.environ.copy()
    env['ASCEND_CUSTOM_OPP_PATH'] = ':'.join(opp_paths) + (':' + env['ASCEND_CUSTOM_OPP_PATH'] if env.get('ASCEND_CUSTOM_OPP_PATH') else '')
    env['LD_LIBRARY_PATH'] = ':'.join(ld_paths) + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')

    cmd = [
        sys.executable, '-u', str(Path(__file__).resolve()),
        '--worker',
        '--npubench-dir', str(npubench_dir),
        '--so-norm', so_paths['FusedAddRmsNormDynamicQuant'],
        '--so-swiglu', so_paths['FusedSwiGluDynamicQuant'],
        '--opapi-norm', opapi_paths.get('FusedAddRmsNormDynamicQuant', ''),
        '--opapi-swiglu', opapi_paths.get('FusedSwiGluDynamicQuant', ''),
        '--batch', str(args.batch),
        '--seq-kv', str(args.seq_kv),
        '--num-experts', str(args.num_experts),
        '--topk-experts', str(args.topk_experts),
        '--warmup', str(args.warmup),
        '--repeat', str(args.repeat),
        '--device', str(args.device),
    ]
    proc = subprocess.run(cmd, env=env, text=True, timeout=300)
    return proc.returncode


if __name__ == '__main__':
    raise SystemExit(main())

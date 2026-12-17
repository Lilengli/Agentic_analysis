"""Benchmark a full end-to-end DeepSeek-V3 Decode Layer (B=16, KV=2048, E=64, topk=8)
across progressive hardware optimization levels on Ascend 910B2C:

  Level 1 (Unfused FP16 Eager):  Standard PyTorch + individual official CANN kernels
  Level 2 (Fused FP16 Eager):    Official CANN fused ops (npu_add_rms_norm, npu_moe_gating_top_k_softmax,
                                 npu_swiglu, npu_sparse_flash_attention, npu_grouped_matmul)
  Level 3 (Fused FP16 ACLGraph): Entire fused layer captured & replayed via torch.npu.NPUGraph
  Level 4a (Fused W8A8 Eager):   Production W8A8 INT8 linear + W8A8 MoE GroupedMatmul + dynamic quant
  Level 4b (Fused W8A8 ACLGraph): Production W8A8 + NPUGraph (closest single-card equivalent to vLLM-Ascend)

Usage on 910B:
  python -u npubench_deepseek_gen/benchmark_official_deepseek_layer_levels.py --batch 16 --seq-kv 2048
"""

import argparse
import json
import math
import time

import torch
import torch_npu


def time_fn(fn, warmup: int, repeat: int, device) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.npu.synchronize(device)
    return (time.perf_counter() - t0) * 1e6 / repeat


def capture_and_time_graph(fn, warmup: int, repeat: int, device) -> float:
    # Warmup on default stream then capture into NPUGraph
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seq-kv', type=int, default=2048)
    parser.add_argument('--num-experts', type=int, default=64)
    parser.add_argument('--topk-experts', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=50)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output', type=str, default='deepseek_official_layer_levels.json')
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    device = torch.device(f'npu:{args.device}')
    dtype = torch.float16

    # DeepSeek-V3 layer dimensions (matching our Level-1 benchmark exactly)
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

    print(
        f'=== DeepSeek-V3 Full Layer Benchmark on NPU:{args.device} '
        f'(B={B}, KV={S_kv}, E={E}, topk={TopK}, H={H}) ===',
        flush=True,
    )

    torch.manual_seed(42)

    # ---------------- Inputs & FP16 Weights ----------------
    hidden = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.02).to(dtype)
    residual = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.02).to(dtype)
    gamma1 = torch.ones(H, dtype=dtype, device=device)
    gamma_q = torch.ones(Q_rank, dtype=dtype, device=device)
    gamma2 = torch.ones(H, dtype=dtype, device=device)

    w_q_a = (torch.randn(H, Q_rank, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    w_q_b_rope = (torch.randn(Q_rank, Num_heads * Rope_dim, dtype=torch.float32, device=device) / math.sqrt(Q_rank)).to(dtype)
    w_kv_a = (torch.randn(H, KV_rank + Rope_dim, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    w_o = (torch.randn(Num_heads * 128, H, dtype=torch.float32, device=device) / math.sqrt(Num_heads * 128)).to(dtype)
    w_router = (torch.randn(H, E, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    w_shared_w13 = (torch.randn(H, Inter * 2, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    w_shared_w2 = (torch.randn(Inter, H, dtype=torch.float32, device=device) / math.sqrt(Inter)).to(dtype)

    w_moe_w13 = (torch.randn(E, H, Inter * 2, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    w_moe_w2 = (torch.randn(E, Inter, H, dtype=torch.float32, device=device) / math.sqrt(Inter)).to(dtype)

    # MLA KV cache & query buffers
    q_nope_4d = (torch.randn(B, 1, Num_heads, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_nope_4d = (torch.randn(B, S_kv, 1, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_rope_4d = (torch.randn(B, S_kv, 1, Rope_dim, dtype=torch.float32, device=device) / math.sqrt(Rope_dim)).to(dtype)
    sparse_idx = torch.arange(S_kv, dtype=torch.int32, device=device).reshape(1, 1, 1, S_kv).expand(B, 1, 1, S_kv).contiguous()
    mla_scale = 1.0 / math.sqrt(KV_rank + Rope_dim)
    # Projection adapter from MLA output [B, 128, 512] -> [B, 128*128] (absorbed v_b slice for proj_o shape parity)
    attn_o_slice = torch.empty(B, Num_heads * 128, dtype=dtype, device=device)

    # Balanced expert counts for MoE GroupedMatmul
    base_cnt = M_moe // E
    rem = M_moe % E
    counts_list = [base_cnt + (1 if i < rem else 0) for i in range(E)]
    group_list_int64 = torch.tensor(counts_list, dtype=torch.int64, device=device)
    group_list_cumsum = torch.cumsum(group_list_int64, dim=0)
    # Token permutation indices for routing
    perm_idx = torch.arange(M_moe, dtype=torch.int32, device=device)
    token_ids = (torch.arange(M_moe, dtype=torch.int64, device=device) // TopK)
    router_weights = torch.full((B, TopK), 1.0 / TopK, dtype=dtype, device=device)

    # ---------------- Level 1: Unfused FP16 Eager ----------------
    def layer_unfused_fp16():
        # 1. Pre-attention residual + RMSNorm (unfused)
        r1 = hidden + residual
        x1, _ = torch_npu.npu_rms_norm(r1, gamma1, epsilon=eps)

        # 2. Q / KV projections + Q RMSNorm
        q_c = torch.matmul(x1, w_q_a)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_rope_flat = torch.matmul(q_c_norm, w_q_b_rope)
        _ = torch.matmul(x1, w_kv_a)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        # 3. MLA Decode Attention
        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        # 4. O projection + residual + post-attention RMSNorm (unfused)
        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_out = torch.matmul(o_in, w_o)
        r2 = r1 + o_out
        x2, _ = torch_npu.npu_rms_norm(r2, gamma2, epsilon=eps)

        # 5. Router + topk softmax (unfused)
        logits = torch.matmul(x2, w_router)
        probs = torch.softmax(logits.float(), dim=-1)
        topk_w, _ = torch.topk(probs, TopK, dim=-1)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)).to(dtype)

        # 6. Shared expert MLP
        sh_gate_up = torch.matmul(x2, w_shared_w13)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_out = torch.matmul(sh_act, w_shared_w2)

        # 7. Routed MoE: gather -> GMM w13 -> SwiGLU -> GMM w2 -> weighted combine
        moe_in = x2.index_select(0, token_ids)
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in], [w_moe_w13], bias=None, group_list=group_list_int64,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act], [w_moe_w2], bias=None, group_list=group_list_int64,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        moe_combined = (gmm2.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # ---------------- Level 2: Fused FP16 Eager ----------------
    has_add_rmsnorm = hasattr(torch_npu, 'npu_add_rms_norm')
    has_gating_topk = hasattr(torch_npu, 'npu_moe_gating_top_k_softmax')
    print(f'Detected fused CANN ops: npu_add_rms_norm={has_add_rmsnorm}, npu_moe_gating_top_k_softmax={has_gating_topk}', flush=True)

    # Pre-allocate static buffers so Level 2 & Level 3 (NPUGraph) use exact same fused body
    def layer_fused_fp16():
        # 1. Fused Add + RMSNorm
        if has_add_rmsnorm:
            x1, _, r1 = torch_npu.npu_add_rms_norm(hidden, residual, gamma1, epsilon=eps)
        else:
            r1 = hidden + residual
            x1, _ = torch_npu.npu_rms_norm(r1, gamma1, epsilon=eps)

        # 2. Q / KV projections + Q RMSNorm
        q_c = torch.matmul(x1, w_q_a)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_rope_flat = torch.matmul(q_c_norm, w_q_b_rope)
        _ = torch.matmul(x1, w_kv_a)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        # 3. MLA Decode Attention
        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        # 4. O projection + Fused Add + RMSNorm
        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_out = torch.matmul(o_in, w_o)
        if has_add_rmsnorm:
            x2, _, r2 = torch_npu.npu_add_rms_norm(o_out, r1, gamma2, epsilon=eps)
        else:
            r2 = r1 + o_out
            x2, _ = torch_npu.npu_rms_norm(r2, gamma2, epsilon=eps)

        # 5. Fused Router + TopK Softmax
        logits = torch.matmul(x2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        # 6. Shared expert MLP
        sh_gate_up = torch.matmul(x2, w_shared_w13)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_out = torch.matmul(sh_act, w_shared_w2)

        # 7. Routed MoE
        moe_in = x2.index_select(0, token_ids)
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in], [w_moe_w13], bias=None, group_list=group_list_int64,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act], [w_moe_w2], bias=None, group_list=group_list_int64,
            split_item=2, group_type=0, group_list_type=1,
        )[0]
        moe_combined = (gmm2.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # ---------------- Level 4: Fused W8A8 INT8 (Production vLLM-Ascend style) ----------------
    w8a8_available = False
    w8a8_err = ''
    layer_fused_w8a8 = None
    try:
        # Prepare INT8 weights + FP32 per-channel scales (dynamic per-token A8 x per-channel W8)
        def make_w8(k_dim, n_dim):
            w_i8 = torch.randint(-64, 64, (k_dim, n_dim), dtype=torch.int8, device=device)
            sc = torch.full((n_dim,), 0.01, dtype=torch.float32, device=device)
            return w_i8, sc

        wq_a_i8, sq_a = make_w8(H, Q_rank)
        wq_b_i8, sq_b = make_w8(Q_rank, Num_heads * Rope_dim)
        wkv_a_i8, skv_a = make_w8(H, KV_rank + Rope_dim)
        wo_i8, so = make_w8(Num_heads * 128, H)
        wsh13_i8, ssh13 = make_w8(H, Inter * 2)
        wsh2_i8, ssh2 = make_w8(Inter, H)

        wmoe13_i8 = torch.randint(-64, 64, (E, H, Inter * 2), dtype=torch.int8, device=device)
        smoe13 = torch.full((E, Inter * 2), 0.01, dtype=torch.float32, device=device)
        wmoe2_i8 = torch.randint(-64, 64, (E, Inter, H), dtype=torch.int8, device=device)
        smoe2 = torch.full((E, H), 0.01, dtype=torch.float32, device=device)

        has_dequant_swiglu_quant = hasattr(torch_npu, 'npu_dequant_swiglu_quant')

        # Probe W8A8 quant_matmul + grouped_matmul signatures once
        x_q_probe, x_sc_probe = torch_npu.npu_dynamic_quant(hidden)
        _ = torch_npu.npu_quant_matmul(
            x_q_probe, wq_a_i8, sq_a, pertoken_scale=x_sc_probe, output_dtype=dtype
        )
        m_q_probe, m_sc_probe = torch_npu.npu_dynamic_quant(hidden.index_select(0, token_ids))
        _ = torch_npu.npu_grouped_matmul(
            [m_q_probe], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[m_sc_probe],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )
        w8a8_available = True
        print(f'W8A8 INT8 dynamic quant probe: PASS (npu_dequant_swiglu_quant={has_dequant_swiglu_quant})', flush=True)

        def _layer_fused_w8a8():
            # 1. Fused Add + RMSNorm + Dynamic Quant
            if has_add_rmsnorm:
                x1, _, r1 = torch_npu.npu_add_rms_norm(hidden, residual, gamma1, epsilon=eps)
            else:
                r1 = hidden + residual
                x1, _ = torch_npu.npu_rms_norm(r1, gamma1, epsilon=eps)
            x1_q, x1_sc = torch_npu.npu_dynamic_quant(x1)

            # 2. W8A8 Q/KV projections
            q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
            q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
            q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
            q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
            _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
            q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

            # 3. MLA Decode Attention (FP16)
            attn_out = torch_npu.npu_sparse_flash_attention(
                q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
                scale_value=mla_scale, sparse_block_size=1,
                query_rope=q_rope_4d, key_rope=kv_rope_4d,
                layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
            )[0].squeeze(1)

            # 4. W8A8 O projection + Fused Add + RMSNorm + Dynamic Quant
            o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
            o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
            o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)
            if has_add_rmsnorm:
                x2, _, r2 = torch_npu.npu_add_rms_norm(o_out, r1, gamma2, epsilon=eps)
            else:
                r2 = r1 + o_out
                x2, _ = torch_npu.npu_rms_norm(r2, gamma2, epsilon=eps)
            x2_q, x2_sc = torch_npu.npu_dynamic_quant(x2)

            # 5. Router (FP16) + Fused TopK Softmax
            logits = torch.matmul(x2, w_router)
            if has_gating_topk:
                topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
                topk_w = topk_w.to(dtype)
            else:
                probs = torch.softmax(logits.float(), dim=-1)
                topk_w, _ = torch.topk(probs, TopK, dim=-1)
                topk_w = topk_w.to(dtype)

            # 6. W8A8 Shared expert MLP
            sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
            sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
            sh_act_q, sh_act_sc = torch_npu.npu_dynamic_quant(sh_act)
            sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

            # 7. W8A8 Routed MoE GroupedMatmul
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

        layer_fused_w8a8 = _layer_fused_w8a8
    except Exception as e:
        w8a8_err = str(e)
        print(f'W8A8 INT8 probe skipped ({w8a8_err})', flush=True)

    # ---------------- Run Benchmarks ----------------
    results = []
    t_l1 = time_fn(layer_unfused_fp16, args.warmup, args.repeat, device)
    results.append(('L1_Unfused_FP16_Eager', t_l1))

    t_l2 = time_fn(layer_fused_fp16, args.warmup, args.repeat, device)
    results.append(('L2_Fused_FP16_Eager', t_l2))

    try:
        t_l3 = capture_and_time_graph(layer_fused_fp16, args.warmup, args.repeat, device)
        results.append(('L3_Fused_FP16_ACLGraph', t_l3))
    except Exception as e:
        print(f'L3 ACLGraph capture failed: {e}', flush=True)

    if w8a8_available and layer_fused_w8a8 is not None:
        t_l4a = time_fn(layer_fused_w8a8, args.warmup, args.repeat, device)
        results.append(('L4a_Fused_W8A8_Eager', t_l4a))
        try:
            t_l4b = capture_and_time_graph(layer_fused_w8a8, args.warmup, args.repeat, device)
            results.append(('L4b_Fused_W8A8_ACLGraph', t_l4b))
        except Exception as e:
            print(f'L4b W8A8 ACLGraph capture failed: {e}', flush=True)

    print('\n=== Official DeepSeek-V3 Full Layer Latency Progression (B=%d, KV=%d, E=%d) ===' % (B, S_kv, E), flush=True)
    print(f'{"Level / Mode":<28} | {"Latency(us)":>12} | {"Speedup vs L1":>14} | {"Delta vs L1":>12}', flush=True)
    print('-' * 76, flush=True)
    for name, us in results:
        sp = t_l1 / us
        delta = (us - t_l1) / t_l1 * 100.0
        print(f'{name:<28} | {us:>12.2f} | {sp:>13.2f}x | {delta:>+11.2f}%', flush=True)

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'batch': B,
                'seq_kv': S_kv,
                'num_experts': E,
                'topk': TopK,
                'results': [{'mode': n, 'us': u, 'speedup_vs_l1': t_l1 / u} for n, u in results],
                'w8a8_error': w8a8_err,
            },
            f,
            indent=2,
        )
    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    main()

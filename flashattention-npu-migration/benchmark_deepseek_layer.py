"""Run and profile one complete DeepSeek-V3/R1 MoE decoder layer (decode) on one Ascend 910B NPU.

Full layer dataflow (single-token or small-batch decode, BF16, ~23 GB HBM for 256 experts):
  1. Input RMSNorm (AIV)
  2. MLA Projections: q_a_proj -> q_a_norm -> q_b_proj (nope+rope) & kv_a_proj (AIC + AIV)
  3. SparseFlashAttention decode (AIC + AIV, 16K KV, Top-K 2048)
  4. MLA Output: bmm(W_uv) -> o_proj + residual add (AIC + AIV)
  5. Post-Attention RMSNorm (AIV)
  6. MoE Gating + InitRouting + GroupedMatmul(w13) + SwiGLU + GroupedMatmul(w2) + Unpermute
  7. Shared Expert (w13 + SwiGLU + w2) + residual add

Use --profile-dir to export trace_view.json (Perfetto) and kernel_details.csv with PipeUtilization
(AIC/AIV MTE1/MTE2/MTE3/FIXP/Cube/Vector ratios) and print a per-kernel summary table.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import time


def alloc_weight(torch, shape, dtype, device, scale):
    w = torch.empty(shape, dtype=dtype, device=device)
    w.normal_(0.0, scale)
    return w


def build_layer_state(torch, device, args, dtype):
    h = args.hidden_size
    q_rank = args.q_lora_rank
    kv_rank = args.kv_lora_rank
    rope_dim = args.rope_dim
    n_heads = args.num_heads
    v_dim = args.v_head_dim
    inter = args.intermediate_size
    n_exp = args.num_experts
    t = args.num_tokens

    torch.manual_seed(args.seed)
    x = torch.randn(t, h, dtype=dtype, device=device) * (1.0 / math.sqrt(h))

    # Norms
    norm1_w = torch.ones(h, dtype=dtype, device=device)
    q_norm_w = torch.ones(q_rank, dtype=dtype, device=device)
    norm2_w = torch.ones(h, dtype=dtype, device=device)

    # MLA weights (absorbed decode form)
    q_a_w = alloc_weight(torch, (h, q_rank), dtype, device, 1.0 / math.sqrt(h))
    q_b_nope_w = alloc_weight(torch, (q_rank, n_heads * kv_rank), dtype, device, 1.0 / math.sqrt(q_rank))
    q_b_rope_w = alloc_weight(torch, (q_rank, n_heads * rope_dim), dtype, device, 1.0 / math.sqrt(q_rank))
    kv_a_w = alloc_weight(torch, (h, kv_rank + rope_dim), dtype, device, 1.0 / math.sqrt(h))
    w_uv = alloc_weight(torch, (n_heads, kv_rank, v_dim), dtype, device, 1.0 / math.sqrt(kv_rank))
    o_w = alloc_weight(torch, (n_heads * v_dim, h), dtype, device, 1.0 / math.sqrt(n_heads * v_dim))

    # Compressed KV cache + sparse indices
    k_cache = alloc_weight(torch, (t, args.seq_kv, 1, kv_rank), dtype, device, 1.0 / math.sqrt(kv_rank))
    kr_cache = alloc_weight(torch, (t, args.seq_kv, 1, rope_dim), dtype, device, 1.0 / math.sqrt(rope_dim))
    num_blocks = args.seq_kv // args.sparse_block_size
    topk_blocks = args.topk_kv // args.sparse_block_size
    rng = torch.Generator().manual_seed(args.seed)
    idx_list = [torch.randperm(num_blocks, generator=rng)[:topk_blocks].sort().values for _ in range(t)]
    sparse_indices = torch.stack(idx_list, dim=0).to(torch.int32).reshape(t, 1, 1, topk_blocks).to(device)

    # MoE weights
    gate_w = alloc_weight(torch, (h, n_exp), dtype, device, 1.0 / math.sqrt(h))
    gate_bias = torch.randn(n_exp, dtype=dtype, device=device) * 0.1
    w13 = alloc_weight(torch, (n_exp, h, 2 * inter), dtype, device, 1.0 / math.sqrt(h))
    w2 = alloc_weight(torch, (n_exp, inter, h), dtype, device, 1.0 / math.sqrt(inter))

    # Shared expert weights
    shared_w13 = alloc_weight(torch, (h, 2 * inter), dtype, device, 1.0 / math.sqrt(h))
    shared_w2 = alloc_weight(torch, (inter, h), dtype, device, 1.0 / math.sqrt(inter))

    return {
        'x': x,
        'norm1_w': norm1_w,
        'q_norm_w': q_norm_w,
        'norm2_w': norm2_w,
        'q_a_w': q_a_w,
        'q_b_nope_w': q_b_nope_w,
        'q_b_rope_w': q_b_rope_w,
        'kv_a_w': kv_a_w,
        'w_uv': w_uv,
        'o_w': o_w,
        'k_cache': k_cache,
        'kr_cache': kr_cache,
        'sparse_indices': sparse_indices,
        'gate_w': gate_w,
        'gate_bias': gate_bias,
        'w13': w13,
        'w2': w2,
        'shared_w13': shared_w13,
        'shared_w2': shared_w2,
    }


def benchmark(torch, call, warmup, repeat):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    events, wall = [], []
    for _ in range(repeat):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        before = time.perf_counter_ns()
        start.record()
        call()
        end.record()
        torch.npu.synchronize()
        wall.append((time.perf_counter_ns() - before) / 1000.0)
        events.append(start.elapsed_time(end) * 1000.0)
    return {
        'event_median_us': statistics.median(events),
        'wall_median_us': statistics.median(wall),
        'event_samples_us': events,
        'wall_samples_us': wall,
    }


def summarize_kernel_csv(csv_path: Path):
    rows = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
    if not rows:
        print(f'[profile] Empty CSV: {csv_path}', flush=True)
        return []

    def get_col(r, *candidates):
        for c in candidates:
            if c in r and r[c] not in ('', 'N/A', None):
                return r[c]
        return '-'

    print(f'\n=== Per-Kernel Data Movement & Compute Summary ({csv_path.name}) ===', flush=True)
    header = (
        f"{'#':>2} | {'Kernel Name':<36} | {'Type':<8} | {'Dur(us)':>8} | "
        f"{'AIC_MAC':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7} | {'AIV_MT3':>7}"
    )
    print(header, flush=True)
    print('-' * len(header), flush=True)
    summary = []
    for i, r in enumerate(rows, 1):
        name = get_col(r, 'Name', 'Op Name')
        ktype = get_col(r, 'Type', 'Task Type')
        dur = get_col(r, 'Duration(us)', 'Task Duration(us)')
        mac = get_col(r, 'aic_mac_ratio', 'mac_ratio')
        aic_mte2 = get_col(r, 'aic_mte2_ratio', 'mte2_ratio')
        fixp = get_col(r, 'aic_fixpipe_ratio', 'fixpipe_ratio')
        vec = get_col(r, 'aiv_vec_ratio', 'vec_ratio')
        aiv_mte2 = get_col(r, 'aiv_mte2_ratio')
        aiv_mte3 = get_col(r, 'aiv_mte3_ratio', 'mte3_ratio')
        print(
            f"{i:>2d} | {name[:36]:<36} | {ktype[:8]:<8} | {dur:>8} | "
            f"{mac:>7} | {aic_mte2:>7} | {fixp:>6} | {vec:>7} | {aiv_mte2:>7} | {aiv_mte3:>7}",
            flush=True,
        )
        summary.append({
            'index': i,
            'name': name,
            'type': ktype,
            'duration_us': dur,
            'aic_mac_ratio': mac,
            'aic_mte2_ratio': aic_mte2,
            'aic_fixpipe_ratio': fixp,
            'aiv_vec_ratio': vec,
            'aiv_mte2_ratio': aiv_mte2,
            'aiv_mte3_ratio': aiv_mte3,
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-tokens', type=int, default=1)
    parser.add_argument('--seq-kv', type=int, default=16384)
    parser.add_argument('--topk-kv', type=int, default=2048)
    parser.add_argument('--sparse-block-size', type=int, default=1)
    parser.add_argument('--num-heads', type=int, default=128)
    parser.add_argument('--q-lora-rank', type=int, default=1536)
    parser.add_argument('--kv-lora-rank', type=int, default=512)
    parser.add_argument('--rope-dim', type=int, default=64)
    parser.add_argument('--v-head-dim', type=int, default=128)
    parser.add_argument('--hidden-size', type=int, default=7168)
    parser.add_argument('--intermediate-size', type=int, default=2048)
    parser.add_argument('--num-experts', type=int, default=256)
    parser.add_argument('--topk-experts', type=int, default=8)
    parser.add_argument('--n-group', type=int, default=8)
    parser.add_argument('--k-group', type=int, default=4)
    parser.add_argument('--routed-scaling-factor', type=float, default=2.5)
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--profile-dir', type=Path, default=Path('prof_deepseek_layer'),
                        help='directory to write trace_view.json and kernel_details.csv (PipeUtilization)')
    parser.add_argument('--no-profile', action='store_true', help='skip profiler capture')
    parser.add_argument('--output', type=Path, default=Path('deepseek_layer_16k.json'))
    args = parser.parse_args()

    if args.seq_kv % args.sparse_block_size != 0 or args.topk_kv % args.sparse_block_size != 0:
        parser.error('sparse-block-size must divide both seq-kv and topk-kv')

    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16
    scale = 1.0 / math.sqrt(args.kv_lora_rank + args.rope_dim)
    active_num = args.num_tokens * args.topk_experts

    print(
        f"device={torch.npu.get_device_name(device)} tokens={args.num_tokens} "
        f"seq_kv={args.seq_kv} topk_kv={args.topk_kv} bs={args.sparse_block_size} "
        f"experts={args.num_experts} topk_exp={args.topk_experts} dtype={args.dtype}",
        flush=True,
    )
    print('[init] allocating one DeepSeek-V3 MoE layer on NPU (~23 GB for 256 experts)...', flush=True)
    st = build_layer_state(torch, device, args, dtype)
    torch.npu.synchronize()
    print('[init] allocation complete.', flush=True)

    def run_layer():
        x = st['x']
        # 1. Input RMSNorm
        h1 = torch_npu.npu_rms_norm(x, st['norm1_w'], epsilon=1e-6)[0]

        # 2. MLA Q & KV projections
        q_c = torch.matmul(h1, st['q_a_w'])
        q_c = torch_npu.npu_rms_norm(q_c, st['q_norm_w'], epsilon=1e-6)[0]
        q_nope = torch.matmul(q_c, st['q_b_nope_w']).reshape(args.num_tokens, 1, args.num_heads, args.kv_lora_rank)
        q_rope = torch.matmul(q_c, st['q_b_rope_w']).reshape(args.num_tokens, 1, args.num_heads, args.rope_dim)
        _kv_new = torch.matmul(h1, st['kv_a_w'])

        # 3. SparseFlashAttention (MLA decode)
        attn_c = torch_npu.npu_sparse_flash_attention(
            q_nope,
            st['k_cache'],
            st['k_cache'],
            st['sparse_indices'],
            scale,
            query_rope=q_rope,
            key_rope=st['kr_cache'],
            sparse_mode=0,
            attention_mode=2,
            layout_query='BSND',
            layout_kv='BSND',
            sparse_block_size=args.sparse_block_size,
        )[0]  # [T, 1, N_heads, kv_lora_rank]

        # 4. Absorbed W_uv + o_proj + residual
        attn_heads = attn_c.reshape(args.num_tokens, args.num_heads, args.kv_lora_rank).transpose(0, 1)  # [H, T, 512]
        attn_v = torch.bmm(attn_heads, st['w_uv']).transpose(0, 1).reshape(args.num_tokens, -1)  # [T, H*128]
        attn_out = torch.matmul(attn_v, st['o_w'])
        res1 = x + attn_out

        # 5. Post-attention RMSNorm
        h2 = torch_npu.npu_rms_norm(res1, st['norm2_w'], epsilon=1e-6)[0]

        # 6. MoE Gating + Routing + GroupedMatmul + SwiGLU + Unpermute
        logits = torch.matmul(h2, st['gate_w'])
        weights, ids, _ = torch_npu.npu_moe_gating_top_k(
            x=logits,
            k=args.topk_experts,
            bias=st['gate_bias'],
            k_group=args.k_group,
            group_count=args.n_group,
            group_select_mode=1,
            renorm=0,
            norm_type=1,
            routed_scaling_factor=args.routed_scaling_factor,
        )
        ids = ids.to(torch.int32)
        weights = weights.to(dtype)

        expanded_x, expanded_row_idx, tokens_per_expert, _ = torch_npu.npu_moe_init_routing_v2(
            h2,
            expert_idx=ids,
            scale=None,
            active_num=active_num,
            expert_capacity=-1,
            expert_num=args.num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[0, args.num_experts],
            quant_mode=-1,
            row_idx_type=1,
        )
        gate_up = torch_npu.npu_grouped_matmul(
            x=[expanded_x],
            weight=[st['w13']],
            bias=None,
            group_list=tokens_per_expert,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        act = torch_npu.npu_swiglu(gate_up, dim=-1)
        down = torch_npu.npu_grouped_matmul(
            x=[act],
            weight=[st['w2']],
            bias=None,
            group_list=tokens_per_expert,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        moe_out = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=down,
            sorted_indices=expanded_row_idx,
            probs=weights,
        )

        # 7. Shared expert + residual
        s_gate_up = torch.matmul(h2, st['shared_w13'])
        s_act = torch_npu.npu_swiglu(s_gate_up, dim=-1)
        shared_out = torch.matmul(s_act, st['shared_w2'])

        return res1 + moe_out + shared_out

    with torch.inference_mode():
        out = run_layer()
        torch.npu.synchronize()
        finite = bool(torch.isfinite(out.cpu().float()).all())
        print(f'[check] output shape={tuple(out.shape)} finite={finite}', flush=True)
        timing = benchmark(torch, run_layer, args.warmup, args.repeat)
        print(
            f"[timing] full_layer event_median_us={timing['event_median_us']:.2f} "
            f"wall_median_us={timing['wall_median_us']:.2f}",
            flush=True,
        )

        report = {
            'device': torch.npu.get_device_name(device),
            'torch': str(torch.__version__),
            'torch_npu': getattr(torch_npu, '__version__', None),
            'cann_path': os.environ.get('ASCEND_TOOLKIT_HOME') or os.environ.get('ASCEND_HOME_PATH'),
            'config': {
                'num_tokens': args.num_tokens,
                'seq_kv': args.seq_kv,
                'topk_kv': args.topk_kv,
                'sparse_block_size': args.sparse_block_size,
                'num_experts': args.num_experts,
                'topk_experts': args.topk_experts,
                'dtype': args.dtype,
            },
            'finite': finite,
            'timing': timing,
        }

        if not args.no_profile:
            prof_dir = args.profile_dir
            if prof_dir.exists():
                prof_dir = prof_dir.with_name(f"{prof_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}")
            print(f'[profile] capturing 1 layer iteration with PipeUtilization into {prof_dir} ...', flush=True)
            aic_metrics_enum = getattr(torch_npu.profiler, 'AiCMetrics', None) or getattr(
                torch_npu.profiler, 'AiCoreMetrics'
            )
            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                aic_metrics=aic_metrics_enum.PipeUtilization,
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                l2_cache=False,
            )
            with torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
            ):
                run_layer()
                torch.npu.synchronize()

            csvs = sorted(prof_dir.rglob('kernel_details.csv'))
            traces = sorted(prof_dir.rglob('trace_view.json'))
            report['profile_dir'] = str(prof_dir)
            report['kernel_details_csv'] = [str(p) for p in csvs]
            report['trace_view_json'] = [str(p) for p in traces]
            if csvs:
                report['kernels'] = summarize_kernel_csv(csvs[0])
            if traces:
                print(f'\n[profile] Perfetto timeline saved to: {traces[0]}', flush=True)

        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

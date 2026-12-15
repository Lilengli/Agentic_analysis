"""4-card (DP4 + EP4) DeepSeek-V3/R1 MoE decode layer with DeepSeek optimizations on Ascend 910B.

DeepSeek optimizations enabled over the naive EP4 baseline:
  1. Offline NZ weight layout cast (eliminates online #6 TransData 320 us overhead)
  2. Zero-AICPU routing preparation (float32 argsort + one_hot sum on AI Core instead of SortAiCpu/BincountAiCpu)
  3. Low-precision INT8 EP Dispatch (npu_dynamic_quant before All-to-All, halving cross-card dispatch traffic)
  4. Two-Batch Overlap (TBO): splits B_local into 2 micro-batches (MB0, MB1) and overlaps:
       - MB0 EP Dispatch (async HCCL) <-> MB1 Attention (MLA + LightningIndexer + SparseFlashAttention)
       - MB1 EP Dispatch (async HCCL) <-> MB0 Local MoE (64 experts W8A8 GMM)
       - MB0 EP Combine  (async HCCL) <-> MB1 Local MoE + MB0 Shared Expert
       - MB1 EP Combine  (async HCCL) <-> MB0 Residual + MB1 Shared Expert

Run on 4 NPUs:
  HCCL_INTRA_ROCE_ENABLE=1 torchrun --nproc_per_node=4 benchmark_deepseek_layer_ep4_tbo.py \
    --num-tokens 16 --seq-kv 131072 --topk-kv 2048 --include-indexer --quant w8a8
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


def alloc_int8_weight(torch, shape, scale_shape, scale_dtype, device):
    w = torch.randint(-64, 64, shape, dtype=torch.int8, device=device)
    s = torch.full(scale_shape, 0.01, dtype=scale_dtype, device=device)
    return w, s


def try_cast_nz(torch_npu, tensor):
    try:
        # 29 = ACL_FORMAT_FRACTAL_NZ
        return torch_npu.npu_format_cast(tensor, 29), True
    except Exception:
        return tensor, False


def build_rank_state(torch, torch_npu, device, rank, world_size, args, dtype):
    h = args.hidden_size
    q_rank = args.q_lora_rank
    kv_rank = args.kv_lora_rank
    rope_dim = args.rope_dim
    n_heads = args.num_heads
    v_dim = args.v_head_dim
    inter = args.intermediate_size
    n_exp_total = args.num_experts
    n_exp_local = n_exp_total // world_size
    t = args.num_tokens

    torch.manual_seed(args.seed + rank)
    x = torch.randn(t, h, dtype=dtype, device=device) * (1.0 / math.sqrt(h))

    norm1_w = torch.ones(h, dtype=dtype, device=device)
    q_norm_w = torch.ones(q_rank, dtype=dtype, device=device)
    norm2_w = torch.ones(h, dtype=dtype, device=device)

    s_dt = torch.bfloat16 if dtype == torch.bfloat16 else torch.float32
    if args.quant == 'w8a8':
        q_a_w, q_a_s = alloc_int8_weight(torch, (h, q_rank), (q_rank,), s_dt, device)
        q_b_rope_w, q_b_rope_s = alloc_int8_weight(torch, (q_rank, n_heads * rope_dim), (n_heads * rope_dim,), s_dt, device)
        o_w, o_s = alloc_int8_weight(torch, (n_heads * v_dim, h), (h,), s_dt, device)
        w13, w13_s = alloc_int8_weight(torch, (n_exp_local, h, 2 * inter), (n_exp_local, 2 * inter), s_dt, device)
        w2, w2_s = alloc_int8_weight(torch, (n_exp_local, inter, h), (n_exp_local, h), s_dt, device)
        shared_w13, shared_w13_s = alloc_int8_weight(torch, (h, 2 * inter), (2 * inter,), s_dt, device)
        shared_w2, shared_w2_s = alloc_int8_weight(torch, (inter, h), (h,), s_dt, device)
    else:
        q_a_w = alloc_weight(torch, (h, q_rank), dtype, device, 1.0 / math.sqrt(h))
        q_b_rope_w = alloc_weight(torch, (q_rank, n_heads * rope_dim), dtype, device, 1.0 / math.sqrt(q_rank))
        o_w = alloc_weight(torch, (n_heads * v_dim, h), dtype, device, 1.0 / math.sqrt(n_heads * v_dim))
        w13 = alloc_weight(torch, (n_exp_local, h, 2 * inter), dtype, device, 1.0 / math.sqrt(h))
        w2 = alloc_weight(torch, (n_exp_local, inter, h), dtype, device, 1.0 / math.sqrt(inter))
        shared_w13 = alloc_weight(torch, (h, 2 * inter), dtype, device, 1.0 / math.sqrt(h))
        shared_w2 = alloc_weight(torch, (inter, h), dtype, device, 1.0 / math.sqrt(inter))
        q_a_s = q_b_rope_s = o_s = w13_s = w2_s = shared_w13_s = shared_w2_s = None

    q_b_nope_w = alloc_weight(torch, (q_rank, n_heads * kv_rank), dtype, device, 1.0 / math.sqrt(q_rank))
    q_b_nope_w, nz_ok = try_cast_nz(torch_npu, q_b_nope_w)

    kv_a_w = alloc_weight(torch, (h, kv_rank + rope_dim), dtype, device, 1.0 / math.sqrt(h))
    w_uv = alloc_weight(torch, (n_heads, kv_rank, v_dim), dtype, device, 1.0 / math.sqrt(kv_rank))

    k_cache = alloc_weight(torch, (t, args.seq_kv, 1, kv_rank), dtype, device, 1.0 / math.sqrt(kv_rank))
    kr_cache = alloc_weight(torch, (t, args.seq_kv, 1, rope_dim), dtype, device, 1.0 / math.sqrt(rope_dim))
    rng = torch.Generator().manual_seed(args.seed + rank)
    idx_list = [torch.randperm(args.seq_kv, generator=rng)[:args.topk_kv].sort().values for _ in range(t)]
    sparse_indices = torch.stack(idx_list, dim=0).to(torch.int32).reshape(t, 1, 1, args.topk_kv).to(device)

    gate_w = alloc_weight(torch, (h, n_exp_total), dtype, device, 1.0 / math.sqrt(h))
    gate_bias = torch.randn(n_exp_total, dtype=dtype, device=device) * 0.1

    state = {
        'x': x,
        'norm1_w': norm1_w,
        'q_norm_w': q_norm_w,
        'norm2_w': norm2_w,
        'q_a_w': q_a_w, 'q_a_s': q_a_s,
        'q_b_nope_w': q_b_nope_w, 'q_b_nope_nz': nz_ok,
        'q_b_rope_w': q_b_rope_w, 'q_b_rope_s': q_b_rope_s,
        'kv_a_w': kv_a_w,
        'w_uv': w_uv,
        'o_w': o_w, 'o_s': o_s,
        'k_cache': k_cache,
        'kr_cache': kr_cache,
        'sparse_indices': sparse_indices,
        'gate_w': gate_w,
        'gate_bias': gate_bias,
        'w13': w13, 'w13_s': w13_s,
        'w2': w2, 'w2_s': w2_s,
        'shared_w13': shared_w13, 'shared_w13_s': shared_w13_s,
        'shared_w2': shared_w2, 'shared_w2_s': shared_w2_s,
    }

    if args.include_indexer:
        h_i = args.indexer_heads
        d_i = args.indexer_dim
        state['idx_q_w'] = alloc_weight(torch, (q_rank, h_i * d_i), dtype, device, 1.0 / math.sqrt(q_rank))
        state['idx_k_w'] = alloc_weight(torch, (h, d_i), dtype, device, 1.0 / math.sqrt(h))
        state['idx_w_w'] = alloc_weight(torch, (h, h_i), dtype, device, 1.0 / math.sqrt(h))
        state['idx_k_cache'] = alloc_weight(torch, (t, args.seq_kv, 1, d_i), dtype, device, 1.0 / math.sqrt(d_i))

    return state


def summarize_kernel_csv(csv_path: Path):
    rows = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return {}

    def get_col(r, *candidates):
        for c in candidates:
            if c in r and r[c] not in ('', 'N/A', None):
                return r[c]
        return '-'

    cats = {'attention_mla': 0.0, 'indexer': 0.0, 'sfa': 0.0, 'moe_gmm': 0.0, 'moe_other': 0.0, 'ep_comm': 0.0, 'shared_and_misc': 0.0}
    for r in rows:
        name = get_col(r, 'Name', 'Op Name')
        try:
            dur = float(get_col(r, 'Duration(us)', 'Task Duration(us)'))
        except ValueError:
            continue
        lname = name.lower()
        if 'lightningindexer' in lname:
            cats['indexer'] += dur
        elif 'sparseflashattention' in lname:
            cats['sfa'] += dur
        elif 'groupedmatmul' in lname:
            cats['moe_gmm'] += dur
        elif 'hcom_' in lname or 'alltoall' in lname:
            cats['ep_comm'] += dur
        elif 'moe' in lname or 'swiglu' in lname or 'sort' in lname or 'gather' in lname:
            cats['moe_other'] += dur
        elif 'matmul' in lname or 'rmsnorm' in lname or 'transdata' in lname or 'transpose' in lname:
            cats['attention_mla'] += dur
        else:
            cats['shared_and_misc'] += dur

    total_kernel_us = sum(cats.values())
    print(f'\n=== Rank 0 Kernel-Time Category Breakdown (sum={total_kernel_us:.1f} us, overlapped on device) ===', flush=True)
    for k, v in cats.items():
        print(f'  {k:<18s}: {v:8.2f} us ({100.0 * v / max(total_kernel_us, 1e-6):5.1f}%)', flush=True)
    return cats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-tokens', type=int, default=16, help='local decode batch per rank (must be even for TBO)')
    parser.add_argument('--seq-kv', type=int, default=131072)
    parser.add_argument('--topk-kv', type=int, default=2048)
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
    parser.add_argument('--include-indexer', action='store_true')
    parser.add_argument('--indexer-heads', type=int, default=64)
    parser.add_argument('--indexer-dim', type=int, default=128)
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--quant', choices=('none', 'w8a8'), default='w8a8')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--profile-dir', type=Path, default=Path('prof_deepseek_layer_ep4_tbo'))
    parser.add_argument('--no-profile', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('deepseek_layer_ep4_tbo.json'))
    args = parser.parse_args()

    if args.num_tokens < 2 or args.num_tokens % 2 != 0:
        parser.error('--num-tokens must be even (>= 2) for Two-Batch Overlap (TBO)')

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    import torch_npu

    dist.init_process_group(backend='hccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get('LOCAL_RANK', rank))
    device = torch.device(f'npu:{local_rank}')
    torch.npu.set_device(device)

    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16
    scale = 1.0 / math.sqrt(args.kv_lora_rank + args.rope_dim)
    n_exp_local = args.num_experts // world_size
    half = args.num_tokens // 2

    st = build_rank_state(torch, torch_npu, device, rank, world_size, args, dtype)
    torch.npu.synchronize()

    if args.quant == 'w8a8':
        xq, xs = torch_npu.npu_dynamic_quant(st['x'][:1])
        scale_dt = torch.float32
        for cand in (torch.bfloat16, torch.float32):
            try:
                torch_npu.npu_quant_matmul(xq, st['q_a_w'], st['q_a_s'].to(cand), pertoken_scale=xs, output_dtype=dtype)
                scale_dt = cand
                break
            except RuntimeError:
                continue
        for k in ('q_a_s', 'q_b_rope_s', 'o_s', 'w13_s', 'w2_s', 'shared_w13_s', 'shared_w2_s'):
            if st[k] is not None and st[k].dtype != scale_dt:
                st[k] = st[k].to(scale_dt)

    if rank == 0:
        print(
            f"world_size={world_size} (DP{world_size}+EP{world_size}+TBO) device={torch.npu.get_device_name(device)} "
            f"local_tokens={args.num_tokens} (2x{half} micro-batches, global={args.num_tokens * world_size}) "
            f"seq_kv={args.seq_kv} local_experts={n_exp_local} q_b_nope_nz={st['q_b_nope_nz']} "
            f"quant={args.quant}",
            flush=True,
        )

    def linear_op(inp, w, w_s):
        if args.quant == 'w8a8':
            xq, xs = torch_npu.npu_dynamic_quant(inp)
            return torch_npu.npu_quant_matmul(xq, w, w_s, pertoken_scale=xs, output_dtype=dtype)
        return torch.matmul(inp, w)

    def gmm_w13_prequant(xq, xs, w, w_s, group_list):
        return torch_npu.npu_grouped_matmul(
            x=[xq], weight=[w], scale=[w_s], per_token_scale=[xs],
            group_list=group_list, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]

    def gmm_op(inp, w, w_s, group_list):
        if args.quant == 'w8a8':
            xq, xs = torch_npu.npu_dynamic_quant(inp)
            return torch_npu.npu_grouped_matmul(
                x=[xq], weight=[w], scale=[w_s], per_token_scale=[xs],
                group_list=group_list, split_item=2, group_type=0, group_list_type=1,
                output_dtype=dtype,
            )[0]
        return torch_npu.npu_grouped_matmul(
            x=[inp], weight=[w], bias=None,
            group_list=group_list, split_item=2, group_type=0, group_list_type=1,
        )[0]

    def run_attention_and_gate(sl):
        x = st['x'][sl]
        b = x.shape[0]
        h1 = torch_npu.npu_rms_norm(x, st['norm1_w'], epsilon=1e-6)[0]
        q_c = linear_op(h1, st['q_a_w'], st['q_a_s'])
        q_c = torch_npu.npu_rms_norm(q_c, st['q_norm_w'], epsilon=1e-6)[0]
        q_nope = torch.matmul(q_c, st['q_b_nope_w']).reshape(b, 1, args.num_heads, args.kv_lora_rank)
        q_rope = linear_op(q_c, st['q_b_rope_w'], st['q_b_rope_s']).reshape(b, 1, args.num_heads, args.rope_dim)
        _kv_new = torch.matmul(h1, st['kv_a_w'])

        if args.include_indexer:
            q_idx = torch.matmul(q_c, st['idx_q_w']).reshape(b, 1, args.indexer_heads, args.indexer_dim)
            w_idx = torch.matmul(h1, st['idx_w_w']).reshape(b, 1, args.indexer_heads)
            _k_idx_new = torch.matmul(h1, st['idx_k_w'])
            sparse_indices = torch_npu.npu_lightning_indexer(
                q_idx, st['idx_k_cache'][sl], w_idx,
                layout_query='BSND', layout_key='BSND',
                sparse_count=args.topk_kv, sparse_mode=0, return_value=False,
            )[0]
        else:
            sparse_indices = st['sparse_indices'][sl]

        attn_c = torch_npu.npu_sparse_flash_attention(
            q_nope, st['k_cache'][sl], st['k_cache'][sl], sparse_indices, scale,
            query_rope=q_rope, key_rope=st['kr_cache'][sl],
            sparse_mode=0, attention_mode=2, layout_query='BSND', layout_kv='BSND',
            sparse_block_size=1,
        )[0]

        attn_heads = attn_c.reshape(b, args.num_heads, args.kv_lora_rank).transpose(0, 1)
        attn_v = torch.bmm(attn_heads, st['w_uv']).transpose(0, 1).reshape(b, -1)
        attn_out = linear_op(attn_v, st['o_w'], st['o_s'])
        res1 = x + attn_out
        h2 = torch_npu.npu_rms_norm(res1, st['norm2_w'], epsilon=1e-6)[0]

        logits = torch.matmul(h2, st['gate_w'])
        weights, ids, _ = torch_npu.npu_moe_gating_top_k(
            x=logits, k=args.topk_experts, bias=st['gate_bias'],
            k_group=args.k_group, group_count=args.n_group,
            group_select_mode=1, renorm=0, norm_type=1,
            routed_scaling_factor=args.routed_scaling_factor,
        )
        return res1, h2, weights.to(dtype), ids.to(torch.int32)

    def launch_dispatch_async(h2, ids):
        # Zero-AICPU routing prep: float32 argsort + one_hot sum on AI Core
        flat_ids = ids.reshape(-1)
        dest_ranks = torch.div(flat_ids, n_exp_local, rounding_mode='floor')
        order = torch.argsort(dest_ranks.float())
        inv_order = torch.argsort(order.float())
        token_indices = torch.div(order, args.topk_experts, rounding_mode='floor')
        send_local_exp = (flat_ids.index_select(0, order) % n_exp_local).to(torch.int32).contiguous()

        # AI Core bincount via one_hot sum (avoids BincountAiCpu)
        send_counts_t = F.one_hot(dest_ranks.to(torch.int64), num_classes=world_size).sum(dim=0).to(torch.int64)
        recv_counts_t = torch.empty_like(send_counts_t)
        dist.all_to_all_single(recv_counts_t, send_counts_t)
        send_splits = send_counts_t.cpu().tolist()
        recv_splits = recv_counts_t.cpu().tolist()
        total_recv = sum(recv_splits)

        # Low-precision INT8 dispatch when W8A8 is enabled (halves cross-card HBM/RoCE payload!)
        if args.quant == 'w8a8':
            h2_q, h2_s = torch_npu.npu_dynamic_quant(h2)
            send_x = h2_q.index_select(0, token_indices).contiguous()
            send_s = h2_s.index_select(0, token_indices).contiguous()
            recv_x = torch.empty((total_recv, args.hidden_size), dtype=torch.int8, device=device)
            recv_s = torch.empty((total_recv,), dtype=torch.float32, device=device)
            w_x = dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, async_op=True)
            w_s = dist.all_to_all_single(recv_s, send_s, output_split_sizes=recv_splits, input_split_sizes=send_splits, async_op=True)
            recv_exp = torch.empty((total_recv,), dtype=torch.int32, device=device)
            w_e = dist.all_to_all_single(recv_exp, send_local_exp, output_split_sizes=recv_splits, input_split_sizes=send_splits, async_op=True)
            works = (w_x, w_s, w_e)
        else:
            send_x = h2.index_select(0, token_indices).contiguous()
            recv_x = torch.empty((total_recv, args.hidden_size), dtype=dtype, device=device)
            recv_s = None
            recv_exp = torch.empty((total_recv,), dtype=torch.int32, device=device)
            w_x = dist.all_to_all_single(recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, async_op=True)
            w_e = dist.all_to_all_single(recv_exp, send_local_exp, output_split_sizes=recv_splits, input_split_sizes=send_splits, async_op=True)
            works = (w_x, w_e)

        return {
            'works': works,
            'recv_x': recv_x,
            'recv_s': recv_s,
            'recv_exp': recv_exp,
            'send_splits': send_splits,
            'recv_splits': recv_splits,
            'total_recv': total_recv,
            'inv_order': inv_order,
            'send_rows': send_x.shape[0],
        }

    def run_local_moe(ctx):
        for w in ctx['works']:
            w.wait()
        total_recv = ctx['total_recv']
        if total_recv == 0:
            return torch.empty((0, args.hidden_size), dtype=dtype, device=device)

        if args.quant == 'w8a8':
            # Route INT8 tokens + float32 scales directly into W8A8 GroupedMatmul (no redundant quant!)
            expanded_x, expanded_row_idx, tokens_per_expert, expanded_s = torch_npu.npu_moe_init_routing_v2(
                ctx['recv_x'],
                expert_idx=ctx['recv_exp'].unsqueeze(1),
                scale=ctx['recv_s'],
                active_num=total_recv,
                expert_capacity=-1,
                expert_num=n_exp_local,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, n_exp_local],
                quant_mode=-1,
                row_idx_type=1,
            )
            gate_up = gmm_w13_prequant(expanded_x, expanded_s, st['w13'], st['w13_s'], tokens_per_expert)
        else:
            expanded_x, expanded_row_idx, tokens_per_expert, _ = torch_npu.npu_moe_init_routing_v2(
                ctx['recv_x'],
                expert_idx=ctx['recv_exp'].unsqueeze(1),
                scale=None,
                active_num=total_recv,
                expert_capacity=-1,
                expert_num=n_exp_local,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[0, n_exp_local],
                quant_mode=-1,
                row_idx_type=1,
            )
            gate_up = gmm_op(expanded_x, st['w13'], st['w13_s'], tokens_per_expert)

        act = torch_npu.npu_swiglu(gate_up, dim=-1)
        down = gmm_op(act, st['w2'], st['w2_s'], tokens_per_expert)
        ones_w = torch.ones((total_recv, 1), dtype=dtype, device=device)
        return torch_npu.npu_moe_token_unpermute(
            permuted_tokens=down, sorted_indices=expanded_row_idx, probs=ones_w
        )

    def launch_combine_async(ctx, local_out):
        combined_x = torch.empty((ctx['send_rows'], args.hidden_size), dtype=dtype, device=device)
        work = dist.all_to_all_single(
            combined_x, local_out,
            output_split_sizes=ctx['send_splits'], input_split_sizes=ctx['recv_splits'],
            async_op=True,
        )
        return work, combined_x

    def run_shared(h2):
        s_gate_up = linear_op(h2, st['shared_w13'], st['shared_w13_s'])
        s_act = torch_npu.npu_swiglu(s_gate_up, dim=-1)
        return linear_op(s_act, st['shared_w2'], st['shared_w2_s'])

    def finish_microbatch(res1, shared_out, weights, ctx, comb_work, combined_x):
        comb_work.wait()
        b = res1.shape[0]
        restored = combined_x.index_select(0, ctx['inv_order']).reshape(b, args.topk_experts, args.hidden_size)
        moe_out = (restored * weights.unsqueeze(-1)).sum(dim=1)
        return res1 + moe_out + shared_out

    sl0 = slice(0, half)
    sl1 = slice(half, args.num_tokens)

    def run_layer_tbo(record=False):
        def _ev():
            if not record:
                return None
            e = torch.npu.Event(enable_timing=True)
            e.record()
            return e

        t0 = _ev()
        # 1. MB0 Attention + Gate
        res1_0, h2_0, w_0, ids_0 = run_attention_and_gate(sl0)
        t_att0 = _ev()
        # 2. Launch MB0 EP Dispatch asynchronously
        ctx0 = launch_dispatch_async(h2_0, ids_0)
        # 3. Overlap MB1 Attention + Gate while MB0 Dispatch is in flight!
        res1_1, h2_1, w_1, ids_1 = run_attention_and_gate(sl1)
        t_att1_and_disp0 = _ev()
        # 4. Launch MB1 EP Dispatch asynchronously
        ctx1 = launch_dispatch_async(h2_1, ids_1)
        # 5. Overlap MB0 Local MoE + MB0 Shared while MB1 Dispatch is in flight!
        local_out_0 = run_local_moe(ctx0)
        shared_0 = run_shared(h2_0)
        t_moe0 = _ev()
        # 6. Launch MB0 EP Combine asynchronously
        comb_w0, comb_x0 = launch_combine_async(ctx0, local_out_0)
        # 7. Overlap MB1 Local MoE + MB1 Shared while MB0 Combine is in flight!
        local_out_1 = run_local_moe(ctx1)
        shared_1 = run_shared(h2_1)
        t_moe1 = _ev()
        # 8. Launch MB1 EP Combine asynchronously & finish MB0
        comb_w1, comb_x1 = launch_combine_async(ctx1, local_out_1)
        out0 = finish_microbatch(res1_0, shared_0, w_0, ctx0, comb_w0, comb_x0)
        out1 = finish_microbatch(res1_1, shared_1, w_1, ctx1, comb_w1, comb_x1)
        out = torch.cat([out0, out1], dim=0)
        t_end = _ev()

        if not record:
            return out
        return {
            'full_layer_tbo': (t0, t_end),
            'mb0_attn': (t0, t_att0),
            'mb0_disp_overlap_mb1_attn': (t_att0, t_att1_and_disp0),
            'mb1_disp_overlap_mb0_moe': (t_att1_and_disp0, t_moe0),
            'mb0_comb_overlap_mb1_moe': (t_moe0, t_moe1),
            'mb1_comb_and_finish': (t_moe1, t_end),
        }

    with torch.inference_mode():
        out = run_layer_tbo(record=False)
        torch.npu.synchronize()
        dist.barrier()
        finite = bool(torch.isfinite(out.cpu().float()).all())
        if rank == 0:
            print(f'[check] rank0 TBO output shape={tuple(out.shape)} finite={finite}', flush=True)

        for _ in range(args.warmup):
            run_layer_tbo(record=False)
        torch.npu.synchronize()
        dist.barrier()

        samples = {}
        wall = []
        for _ in range(args.repeat):
            dist.barrier()
            before = time.perf_counter_ns()
            ev = run_layer_tbo(record=True)
            torch.npu.synchronize()
            wall.append((time.perf_counter_ns() - before) / 1000.0)
            for k, (s, e) in ev.items():
                samples.setdefault(k, []).append(s.elapsed_time(e) * 1000.0)

        medians = {f'{k}_median_us': statistics.median(v) for k, v in samples.items()}
        medians['wall_median_us'] = statistics.median(wall)

        if rank == 0:
            full_us = medians['full_layer_tbo_median_us']
            print(f"\n[timing rank0 TBO] full_layer={full_us:.2f} us (wall={medians['wall_median_us']:.2f} us)", flush=True)
            for k in (
                'mb0_attn',
                'mb0_disp_overlap_mb1_attn',
                'mb1_disp_overlap_mb0_moe',
                'mb0_comb_overlap_mb1_moe',
                'mb1_comb_and_finish',
            ):
                val = medians[f'{k}_median_us']
                print(f'  {k:<28s}: {val:8.2f} us ({100.0 * val / full_us:5.1f}%)', flush=True)

        cats = None
        if not args.no_profile:
            dist.barrier()
            if rank == 0:
                prof_dir = args.profile_dir
                if prof_dir.exists():
                    prof_dir = prof_dir.with_name(f"{prof_dir.name}_{time.strftime('%Y%m%d_%H%M%S')}")
                aic_enum = getattr(torch_npu.profiler, 'AiCMetrics', None) or getattr(
                    torch_npu.profiler, 'AiCoreMetrics'
                )
                exp_cfg = torch_npu.profiler._ExperimentalConfig(
                    aic_metrics=aic_enum.PipeUtilization,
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
                    run_layer_tbo(record=False)
                    torch.npu.synchronize()
                csvs = sorted(prof_dir.rglob('kernel_details.csv'))
                if csvs:
                    cats = summarize_kernel_csv(csvs[0])
            else:
                run_layer_tbo(record=False)
                torch.npu.synchronize()

        if rank == 0:
            cfg = dict(vars(args))
            cfg['profile_dir'] = str(args.profile_dir)
            cfg['output'] = str(args.output)
            report = {
                'world_size': world_size,
                'device': torch.npu.get_device_name(device),
                'config': cfg,
                'finite': finite,
                'timing': medians,
                'kernel_categories_us': cats,
            }
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(f'Saved {args.output}', flush=True)

    dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())

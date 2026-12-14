"""Check and benchmark PagedAttention decode on Ascend NPU using torch_npu.npu_fused_infer_attention_score.

Compares sequential physical block_table vs fragmented random physical block_table
at one or more block_size values (e.g. 32, or 16 32 64 128) under fixed total KV length.
"""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time


def build_inputs(torch, batch, seq_kv, num_heads, num_kv_heads, head_dim, block_size, pool_factor, dtype, seed):
    if seq_kv % block_size != 0:
        raise ValueError(f'seq_kv ({seq_kv}) must be divisible by block_size ({block_size})')
    if num_heads % num_kv_heads != 0:
        raise ValueError(f'num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})')

    rng = torch.Generator().manual_seed(seed)
    num_blocks_per_seq = seq_kv // block_size
    total_used_blocks = batch * num_blocks_per_seq
    pool_blocks = total_used_blocks * pool_factor

    q = torch.randn(batch, num_heads, 1, head_dim, generator=rng, dtype=dtype)
    k_logical = torch.randn(batch, num_kv_heads, seq_kv, head_dim, generator=rng, dtype=dtype)
    v_logical = torch.randn(batch, num_kv_heads, seq_kv, head_dim, generator=rng, dtype=dtype)

    # PagedAttention BNSD cache layout: [pool_blocks, num_kv_heads, block_size, head_dim]
    seq_table = torch.arange(total_used_blocks, dtype=torch.int32).reshape(batch, num_blocks_per_seq)
    k_cache_seq = torch.zeros(pool_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
    v_cache_seq = torch.zeros(pool_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
    k_blocks = k_logical.reshape(batch, num_kv_heads, num_blocks_per_seq, block_size, head_dim).permute(
        0, 2, 1, 3, 4
    )
    v_blocks = v_logical.reshape(batch, num_kv_heads, num_blocks_per_seq, block_size, head_dim).permute(
        0, 2, 1, 3, 4
    )
    for b in range(batch):
        idx = seq_table[b].long()
        k_cache_seq[idx] = k_blocks[b]
        v_cache_seq[idx] = v_blocks[b]

    # Fragmented random physical layout: logical blocks scattered across pool_blocks
    rand_table = torch.randperm(pool_blocks, generator=rng)[:total_used_blocks].to(torch.int32).reshape(
        batch, num_blocks_per_seq
    )
    k_cache_rand = torch.zeros(pool_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
    v_cache_rand = torch.zeros(pool_blocks, num_kv_heads, block_size, head_dim, dtype=dtype)
    for b in range(batch):
        idx = rand_table[b].long()
        k_cache_rand[idx] = k_blocks[b]
        v_cache_rand[idx] = v_blocks[b]

    scale = 1.0 / math.sqrt(head_dim)
    repeat_factor = num_heads // num_kv_heads
    qf = q.float()  # [B, H, 1, D]
    kf = k_logical.float().repeat_interleave(repeat_factor, dim=1)  # [B, H, S, D]
    vf = v_logical.float().repeat_interleave(repeat_factor, dim=1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    probs = torch.softmax(scores, dim=-1)
    reference = torch.matmul(probs, vf).contiguous()  # [B, H, 1, D]

    return (
        q,
        k_cache_seq,
        v_cache_seq,
        seq_table,
        k_cache_rand,
        v_cache_rand,
        rand_table,
        scale,
        reference,
    )


def check(torch, output, reference):
    if output.shape != reference.shape:
        raise RuntimeError(f'unexpected result shape {tuple(output.shape)} vs {tuple(reference.shape)}')
    output = output.cpu().float()
    error = (output - reference).abs()
    matched = torch.isclose(output, reference, atol=0.05, rtol=0.05).float().mean().item()
    finite = bool(torch.isfinite(output).all())
    return {
        'correct': finite and matched >= 0.995,
        'finite': finite,
        'matched_ratio': matched,
        'max_abs_error': error.max().item() if finite else None,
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
        elapsed = start.elapsed_time(end) * 1000.0
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f'invalid NPU Event duration: {elapsed}')
        events.append(elapsed)
    return {
        'event_median_us': statistics.median(events),
        'wall_median_us': statistics.median(wall),
        'event_samples_us': events,
        'wall_samples_us': wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--seq-kv', type=int, default=16384)
    parser.add_argument('--num-heads', type=int, default=32)
    parser.add_argument('--num-kv-heads', type=int, default=8)
    parser.add_argument('--head-dim', type=int, default=128)
    parser.add_argument('--block-size', type=int, nargs='+', default=[32],
                        help='one or more block_size values dividing seq-kv (e.g. 32, or 16 32 64 128)')
    parser.add_argument('--pool-factor', type=int, default=4,
                        help='physical KV pool multiplier to simulate fragmented page allocation')
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--output', type=Path, default=Path('paged_attention_npu.json'))
    args = parser.parse_args()

    for bs in args.block_size:
        if bs < 1 or args.seq_kv % bs != 0:
            parser.error(f'block-size must divide seq-kv ({args.seq_kv}), got {bs}')

    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16
    elem_bytes = 2

    report = {
        'device': torch.npu.get_device_name(device),
        'torch': str(torch.__version__),
        'torch_npu': getattr(torch_npu, '__version__', None),
        'cann_path': os.environ.get('ASCEND_TOOLKIT_HOME') or os.environ.get('ASCEND_HOME_PATH'),
        'shape': {
            'batch': args.batch,
            'seq_q': 1,
            'seq_kv': args.seq_kv,
            'num_heads': args.num_heads,
            'num_kv_heads': args.num_kv_heads,
            'head_dim': args.head_dim,
            'pool_factor': args.pool_factor,
            'dtype': args.dtype,
        },
        'runs': [],
    }
    print(f"device={report['device']} shape={report['shape']}", flush=True)

    actual_seq_kv = [args.seq_kv] * args.batch
    summaries = []

    with torch.inference_mode():
        for bs in args.block_size:
            chunk_bytes_kv_single = bs * args.num_kv_heads * args.head_dim * elem_bytes
            print(f'\n[block_size={bs}] chunk_bytes(K or V)={chunk_bytes_kv_single} B, num_blocks={args.seq_kv // bs}', flush=True)
            (
                q,
                k_seq,
                v_seq,
                t_seq,
                k_rand,
                v_rand,
                t_rand,
                scale,
                reference,
            ) = build_inputs(
                torch,
                args.batch,
                args.seq_kv,
                args.num_heads,
                args.num_kv_heads,
                args.head_dim,
                bs,
                args.pool_factor,
                dtype,
                args.seed,
            )
            q_npu = q.to(device)
            entry = {
                'block_size': bs,
                'num_blocks': args.seq_kv // bs,
                'chunk_bytes_k_or_v': chunk_bytes_kv_single,
                'results': {},
            }

            for mode, kc, vc, bt in (
                ('sequential', k_seq, v_seq, t_seq),
                ('random_aic_direct', k_rand, v_rand, t_rand),
            ):
                kc_npu, vc_npu, bt_npu = kc.to(device), vc.to(device), bt.to(device)

                def call():
                    return torch_npu.npu_fused_infer_attention_score(
                        q_npu,
                        kc_npu,
                        vc_npu,
                        num_heads=args.num_heads,
                        num_key_value_heads=args.num_kv_heads,
                        input_layout='BNSD',
                        scale=scale,
                        block_table=bt_npu,
                        block_size=bs,
                        actual_seq_lengths_kv=actual_seq_kv,
                    )[0]

                res = {}
                try:
                    out = call()
                    res.update(check(torch, out, reference))
                    if res['correct']:
                        res.update(benchmark(torch, call, args.warmup, args.repeat))
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    res.update(status='failed', error=f'{type(exc).__name__}: {exc}')

                entry['results'][mode] = res
                print(
                    f'  {mode:18s}',
                    {k: v for k, v in res.items() if not k.endswith('_samples_us')},
                    flush=True,
                )

                if mode == 'random_aic_direct':
                    flat_idx = bt_npu.reshape(-1).to(torch.int64)

                    def aiv_gather_pack():
                        # AIV gathers scattered physical blocks into contiguous BNSD [B, N_kv, seq_kv, D]
                        kd = (
                            kc_npu.index_select(0, flat_idx)
                            .reshape(args.batch, args.seq_kv // bs, args.num_kv_heads, bs, args.head_dim)
                            .permute(0, 2, 1, 3, 4)
                            .contiguous()
                            .reshape(args.batch, args.num_kv_heads, args.seq_kv, args.head_dim)
                        )
                        vd = (
                            vc_npu.index_select(0, flat_idx)
                            .reshape(args.batch, args.seq_kv // bs, args.num_kv_heads, bs, args.head_dim)
                            .permute(0, 2, 1, 3, 4)
                            .contiguous()
                            .reshape(args.batch, args.num_kv_heads, args.seq_kv, args.head_dim)
                        )
                        return kd, vd

                    def staged_call():
                        kd, vd = aiv_gather_pack()
                        return torch_npu.npu_fused_infer_attention_score(
                            q_npu,
                            kd,
                            vd,
                            num_heads=args.num_heads,
                            num_key_value_heads=args.num_kv_heads,
                            input_layout='BNSD',
                            scale=scale,
                            actual_seq_lengths_kv=actual_seq_kv,
                        )[0]

                    staged_res = {}
                    try:
                        out_staged = staged_call()
                        staged_res.update(check(torch, out_staged, reference))
                        if staged_res['correct']:
                            staged_res.update(benchmark(torch, staged_call, args.warmup, args.repeat))
                            gather_only = benchmark(torch, aiv_gather_pack, args.warmup, args.repeat)
                            kd_fixed, vd_fixed = aiv_gather_pack()
                            dense_only = benchmark(
                                torch,
                                lambda: torch_npu.npu_fused_infer_attention_score(
                                    q_npu,
                                    kd_fixed,
                                    vd_fixed,
                                    num_heads=args.num_heads,
                                    num_key_value_heads=args.num_kv_heads,
                                    input_layout='BNSD',
                                    scale=scale,
                                    actual_seq_lengths_kv=actual_seq_kv,
                                )[0],
                                args.warmup,
                                args.repeat,
                            )
                            staged_res['aiv_gather_only_us'] = gather_only['event_median_us']
                            staged_res['aic_dense_only_us'] = dense_only['event_median_us']
                            del kd_fixed, vd_fixed
                    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                        staged_res.update(status='failed', error=f'{type(exc).__name__}: {exc}')

                    entry['results']['random_aiv_staged'] = staged_res
                    print(
                        f'  {"random_aiv_staged":18s}',
                        {k: v for k, v in staged_res.items() if not k.endswith('_samples_us')},
                        flush=True,
                    )

                del kc_npu, vc_npu, bt_npu
                torch.npu.empty_cache()

            seq_us = entry['results'].get('sequential', {}).get('event_median_us')
            rand_us = entry['results'].get('random_aic_direct', {}).get('event_median_us')
            staged_us = entry['results'].get('random_aiv_staged', {}).get('event_median_us')
            gather_us = entry['results'].get('random_aiv_staged', {}).get('aiv_gather_only_us')
            dense_us = entry['results'].get('random_aiv_staged', {}).get('aic_dense_only_us')
            if seq_us and rand_us and staged_us:
                line = (
                    f'bs={bs:>3d}  chunk/head={bs * args.head_dim * elem_bytes:>6d} B  '
                    f'seq_aic={seq_us:.2f} us  rand_aic={rand_us:.2f} us  '
                    f'aiv_staged={staged_us:.2f} us (gather={gather_us:.2f} + dense={dense_us:.2f})  '
                    f'staged/rand_aic={staged_us / rand_us:.3f}x'
                )
                print('  ' + line, flush=True)
                summaries.append(line)

            report['runs'].append(entry)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    if summaries:
        print('\n=== Summary ===', flush=True)
        for line in summaries:
            print(line, flush=True)
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

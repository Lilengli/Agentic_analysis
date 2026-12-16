"""Compare BF16 npu_lightning_indexer vs INT8 npu_quant_lightning_indexer on DeepSeek-V4 CSA configs.

Uses the exact official PA_BSND (block_size=128) INT8 signature from CANN ops-transformer:
  query:               [B, 1, 64, 128] int8
  key:                 [B * num_blocks, 128, 1, 128] int8
  weights:             [B, 1, 64] float16
  query_dequant_scale: [B, 1, 64] float16
  key_dequant_scale:   [B * num_blocks, 128, 1] float16

Run on the NPU host:
  python -u benchmark_quant_lightning_indexer.py --batches 16 32 64 --profile
"""

import argparse
import csv
import json
import math
import statistics
from datetime import datetime
from pathlib import Path


def parse_indexer_pmu(csv_path: Path):
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            name = r.get('Name') or r.get('Op Name') or ''
            if 'LightningIndexer' in name or 'lightning_indexer' in name or 'Indexer' in name:
                return {
                    'kernel': name,
                    'dur_us': r.get('Duration(us)', r.get('Task Duration(us)', '-')),
                    'aic_mac': r.get('aic_mac_ratio', r.get('mac_ratio', '-')),
                    'aic_mte1': r.get('aic_mte1_ratio', '-'),
                    'aic_mte2': r.get('aic_mte2_ratio', r.get('mte2_ratio', '-')),
                    'fixp': r.get('aic_fixpipe_ratio', r.get('fixpipe_ratio', '-')),
                    'aiv_vec': r.get('aiv_vec_ratio', r.get('vec_ratio', '-')),
                    'aiv_mte2': r.get('aiv_mte2_ratio', '-'),
                    'aiv_mte3': r.get('aiv_mte3_ratio', r.get('mte3_ratio', '-')),
                }
    return None


def time_and_profile(torch, torch_npu, fn, warmup, repeat, do_profile, tag):
    with torch.inference_mode():
        out = fn()
        torch.npu.synchronize()
        out_shape = tuple(out[0].shape) if isinstance(out, (tuple, list)) else tuple(out.shape)

        for _ in range(warmup):
            fn()
        torch.npu.synchronize()

        evs = []
        for _ in range(repeat):
            s_ev = torch.npu.Event(enable_timing=True)
            e_ev = torch.npu.Event(enable_timing=True)
            s_ev.record()
            fn()
            e_ev.record()
            torch.npu.synchronize()
            evs.append(s_ev.elapsed_time(e_ev) * 1000.0)

        pmu = None
        if do_profile:
            prof_dir = Path('prof_quant_li') / f'{tag}_{datetime.now().strftime("%H%M%S")}'
            prof_dir.mkdir(parents=True, exist_ok=True)
            exp_cfg = torch_npu.profiler._ExperimentalConfig(
                profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            )
            with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU],
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(prof_dir)),
            ):
                fn()
                torch.npu.synchronize()
            csvs = sorted(prof_dir.rglob('kernel_details.csv'))
            if csvs:
                pmu = parse_indexer_pmu(csvs[-1])

    return round(statistics.median(evs), 2), list(out_shape), pmu


def bench_bf16(torch, torch_npu, device, b, s_idx, topk, h_i, d_i, warmup, repeat, do_profile, tag):
    torch.manual_seed(0)
    q = (torch.randn(b, 1, h_i, d_i, dtype=torch.float32, device=device) / math.sqrt(d_i)).to(torch.bfloat16)
    k = (torch.randn(b, s_idx, 1, d_i, dtype=torch.float32, device=device) / math.sqrt(d_i)).to(torch.bfloat16)
    w = (torch.randn(b, 1, h_i, dtype=torch.float32, device=device) / math.sqrt(h_i)).to(torch.bfloat16)

    def fn():
        return torch_npu.npu_lightning_indexer(
            q, k, w,
            layout_query='BSND', layout_key='BSND',
            sparse_count=topk, sparse_mode=0, return_value=False,
        )

    dur, shape, pmu = time_and_profile(torch, torch_npu, fn, warmup, repeat, do_profile, f'bf16_{tag}')
    del q, k, w
    torch.npu.empty_cache()
    k_bytes = b * s_idx * d_i * 2
    return {
        'dur_us': dur,
        'k_mb': round(k_bytes / (1024 * 1024), 1),
        'eff_bw_gbps': round((k_bytes / (dur * 1e-6)) / 1e9, 1),
        'out_shape': shape,
        'pmu': pmu,
    }


def bench_int8(torch, torch_npu, device, b, s_idx, topk, h_i, d_i, block_size, warmup, repeat, do_profile, tag):
    torch.manual_seed(0)
    num_blocks_per_req = (s_idx + block_size - 1) // block_size
    total_blocks = b * num_blocks_per_req

    q = torch.randint(-128, 127, (b, 1, h_i, d_i), dtype=torch.int8, device=device)
    k = torch.randint(-128, 127, (total_blocks, block_size, 1, d_i), dtype=torch.int8, device=device)
    w = (torch.rand(b, 1, h_i, dtype=torch.float16, device=device) * 0.01)
    q_scale = torch.rand(b, 1, h_i, dtype=torch.float16, device=device)
    k_scale = torch.rand(total_blocks, block_size, 1, dtype=torch.float16, device=device)
    block_table = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(b, num_blocks_per_req)
    act_q = torch.full((b,), 1, dtype=torch.int32, device=device)
    act_k = torch.full((b,), s_idx, dtype=torch.int32, device=device)

    def fn():
        return torch_npu.npu_quant_lightning_indexer(
            q, k, w, q_scale, k_scale,
            actual_seq_lengths_query=act_q,
            actual_seq_lengths_key=act_k,
            block_table=block_table,
            query_quant_mode=0,
            key_quant_mode=0,
            layout_query='BSND',
            layout_key='PA_BSND',
            sparse_count=topk,
            sparse_mode=0,
        )

    dur, shape, pmu = time_and_profile(torch, torch_npu, fn, warmup, repeat, do_profile, f'int8_{tag}')
    del q, k, w, q_scale, k_scale, block_table, act_q, act_k
    torch.npu.empty_cache()
    # int8 key (128 B/tok) + fp16 key_dequant_scale (2 B/tok) = 130 B/tok
    k_bytes = b * s_idx * (d_i * 1 + 2)
    return {
        'dur_us': dur,
        'k_mb': round(k_bytes / (1024 * 1024), 1),
        'eff_bw_gbps': round((k_bytes / (dur * 1e-6)) / 1e9, 1),
        'out_shape': shape,
        'pmu': pmu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--indexer-heads', type=int, default=64)
    parser.add_argument('--indexer-dim', type=int, default=128)
    parser.add_argument('--block-size', type=int, default=128)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=30)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('quant_lightning_indexer_bench.json'))
    args = parser.parse_args()

    import acl
    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    soc = acl.get_soc_name()
    has_quant = hasattr(torch_npu, 'npu_quant_lightning_indexer')
    print(f'device={soc} has_npu_quant_lightning_indexer={has_quant}', flush=True)
    if not has_quant:
        raise RuntimeError(
            'torch_npu.npu_quant_lightning_indexer is not available in this torch_npu build. '
            f'Available indexer ops: {[n for n in dir(torch_npu) if "indexer" in n.lower()]}'
        )

    configs = [
        ('V3.2_DSA_128K',    131072, 2048),
        ('V4_Pro_CSA_128K',   32768, 1024),
        ('V4_Pro_CSA_512K',  131072, 1024),
        ('V4_Pro_CSA_1M',    262144, 1024),
    ]

    hdr = (
        f"{'Case':<22} | {'BF16(us)':>9} | {'INT8(us)':>9} | {'Speedup':>8} | "
        f"{'BF16_MB':>7} | {'INT8_MB':>7} | {'BF16_BW':>7} | {'INT8_BW':>7}"
    )
    print(f'\n=== BF16 npu_lightning_indexer vs INT8 npu_quant_lightning_indexer (PA_BSND bs={args.block_size}) ===')
    print(hdr)
    print('-' * len(hdr))

    results = {'device': soc, 'runs': []}
    pmu_rows = []

    for b in args.batches:
        for label, s_idx, topk in configs:
            tag = f'{label}_b{b}'
            do_prof = args.profile and (b == args.batches[0])
            bf = bench_bf16(torch, torch_npu, device, b, s_idx, topk,
                            args.indexer_heads, args.indexer_dim, args.warmup, args.repeat, do_prof, tag)
            try:
                q8 = bench_int8(torch, torch_npu, device, b, s_idx, topk,
                                args.indexer_heads, args.indexer_dim, args.block_size,
                                args.warmup, args.repeat, do_prof, tag)
            except Exception as exc:
                print(f"{tag:<22} | {bf['dur_us']:>9.2f} | FAILED: {exc}", flush=True)
                continue

            sp = bf['dur_us'] / q8['dur_us']
            print(
                f"{tag:<22} | {bf['dur_us']:>9.2f} | {q8['dur_us']:>9.2f} | {sp:>7.2f}x | "
                f"{bf['k_mb']:>7.1f} | {q8['k_mb']:>7.1f} | {bf['eff_bw_gbps']:>7.1f} | {q8['eff_bw_gbps']:>7.1f}",
                flush=True,
            )
            results['runs'].append({'case': tag, 'batch': b, 's_idx': s_idx, 'topk': topk, 'bf16': bf, 'int8': q8})
            if bf['pmu']:
                pmu_rows.append((f'{tag} [BF16]', bf['pmu']))
            if q8['pmu']:
                pmu_rows.append((f'{tag} [INT8]', q8['pmu']))
        print('-' * len(hdr), flush=True)

    if pmu_rows:
        print(f'\n=== PipeUtilization PMU Comparison (B={args.batches[0]}) ===')
        ph = f"{'Case':<29} | {'Dur(us)':>9} | {'AIC_MAC':>7} | {'AIC_MT1':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7} | {'AIV_MT3':>7}"
        print(ph)
        print('-' * len(ph))
        for name, p in pmu_rows:
            print(
                f"{name:<29} | {str(p['dur_us']):>9} | {str(p['aic_mac']):>7} | {str(p['aic_mte1']):>7} | "
                f"{str(p['aic_mte2']):>7} | {str(p['fixp']):>6} | {str(p['aiv_vec']):>7} | "
                f"{str(p['aiv_mte2']):>7} | {str(p['aiv_mte3']):>7}"
            )

    args.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

"""Benchmark DeepSeek-V4 Compressed Sparse Attention (CSA) LightningIndexer vs V3.2 DSA on Ascend 910B.

DeepSeek-V4 CSA (arXiv:2606.19348):
  - 4:1 sequence compression (m=4): S_comp = S_raw // 4
  - LightningIndexer selects topk=1024 (V4-Pro) or topk=512 (V4-Flash) compressed entries
  - Local uncompressed sliding window: 128 tokens

Compares V3.2 DSA (m=1, topk=2048) against V4-Pro/Flash CSA (m=4, topk=1024/512) at 128K, 512K,
and 1M raw context lengths, with optional PipeUtilization PMU capture.

Run on the NPU host:
  python -u benchmark_v4_csa_indexer.py --batches 16 32 64 --profile
"""

import argparse
import csv
import json
import math
import statistics
import time
from datetime import datetime
from pathlib import Path


def summarize_kernel_csv(csv_path: Path):
    rows = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def get_col(r, *cands):
        for c in cands:
            if c in r and r[c] not in ('', 'N/A', None):
                return r[c]
        return '-'

    for r in rows:
        name = get_col(r, 'Name', 'Op Name')
        if 'LightningIndexer' in name or 'lightning_indexer' in name:
            return {
                'kernel': name,
                'dur_us': get_col(r, 'Duration(us)', 'Task Duration(us)'),
                'aic_mac': get_col(r, 'aic_mac_ratio', 'mac_ratio'),
                'aic_mte2': get_col(r, 'aic_mte2_ratio', 'mte2_ratio'),
                'fixp': get_col(r, 'aic_fixpipe_ratio', 'fixpipe_ratio'),
                'aiv_vec': get_col(r, 'aiv_vec_ratio', 'vec_ratio'),
                'aiv_mte2': get_col(r, 'aiv_mte2_ratio'),
                'aiv_mte3': get_col(r, 'aiv_mte3_ratio', 'mte3_ratio'),
            }
    return None


def bench_indexer_case(torch, torch_npu, device, dtype, batch, s_comp, topk, h_i, d_i, warmup, repeat, do_profile, tag):
    torch.manual_seed(0)
    q = (torch.randn(batch, 1, h_i, d_i, dtype=torch.float32) / math.sqrt(d_i)).to(dtype).to(device)
    k = (torch.randn(batch, s_comp, 1, d_i, dtype=torch.float32) / math.sqrt(d_i)).to(dtype).to(device)
    w = (torch.randn(batch, 1, h_i, dtype=torch.float32) / math.sqrt(h_i)).to(dtype).to(device)

    def run_once():
        return torch_npu.npu_lightning_indexer(
            q,
            k,
            w,
            layout_query='BSND',
            layout_key='BSND',
            sparse_count=topk,
            sparse_mode=0,
            return_value=False,
        )[0]

    with torch.inference_mode():
        out = run_once()
        torch.npu.synchronize()
        out_shape = tuple(out.shape)

        for _ in range(warmup):
            run_once()
        torch.npu.synchronize()

        ev_samples = []
        wall_samples = []
        for _ in range(repeat):
            s_ev = torch.npu.Event(enable_timing=True)
            e_ev = torch.npu.Event(enable_timing=True)
            t0 = time.perf_counter_ns()
            s_ev.record()
            run_once()
            e_ev.record()
            torch.npu.synchronize()
            wall_samples.append((time.perf_counter_ns() - t0) / 1000.0)
            ev_samples.append(s_ev.elapsed_time(e_ev) * 1000.0)

        pmu = None
        if do_profile:
            prof_dir = Path('prof_v4_csa_indexer') / f'{tag}_{datetime.now().strftime("%H%M%S")}'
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
                run_once()
                torch.npu.synchronize()
            csvs = sorted(prof_dir.rglob('kernel_details.csv'))
            if csvs:
                pmu = summarize_kernel_csv(csvs[-1])

    del q, k, w, out
    torch.npu.empty_cache()

    k_bytes = batch * s_comp * d_i * (2 if dtype in (torch.bfloat16, torch.float16) else 1)
    ev_med = statistics.median(ev_samples)
    eff_bw_gbps = (k_bytes / (ev_med * 1e-6)) / 1e9
    return {
        'out_shape': list(out_shape),
        'k_mb': round(k_bytes / (1024 * 1024), 2),
        'event_median_us': round(ev_med, 2),
        'wall_median_us': round(statistics.median(wall_samples), 2),
        'eff_k_bw_gbps': round(eff_bw_gbps, 1),
        'pmu': pmu,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--indexer-heads', type=int, default=64)
    parser.add_argument('--indexer-dim', type=int, default=128)
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=30)
    parser.add_argument('--profile', action='store_true',
                        help='Capture PipeUtilization PMU for the first batch size on each config')
    parser.add_argument('--output', type=Path, default=Path('v4_csa_indexer_bench.json'))
    args = parser.parse_args()

    import acl
    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    soc = acl.get_soc_name()
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16

    # Report any available lightning_indexer variants on this CANN version (e.g. quant).
    idx_ops = sorted(n for n in dir(torch_npu) if 'indexer' in n.lower())
    print(f'device={soc} dtype={args.dtype} H_I={args.indexer_heads} d_I={args.indexer_dim}', flush=True)
    print(f'available torch_npu indexer ops: {idx_ops}\n', flush=True)

    # (label, raw_seq_kv, compression_m, topk)
    configs = [
        ('V3.2_DSA_128K',      131072, 1, 2048),
        ('V4_Pro_CSA_128K',    131072, 4, 1024),
        ('V4_Flash_CSA_128K',  131072, 4,  512),
        ('V4_Pro_CSA_512K',    524288, 4, 1024),
        ('V4_Pro_CSA_1M',     1048576, 4, 1024),
    ]

    results = {
        'device': soc,
        'dtype': args.dtype,
        'indexer_heads': args.indexer_heads,
        'indexer_dim': args.indexer_dim,
        'available_ops': idx_ops,
        'runs': [],
    }

    header = (
        f"{'Config':<18} | {'B':>3} | {'S_raw':>7} | {'m':>2} | {'S_idx':>6} | {'TopK':>4} | "
        f"{'K_MB':>7} | {'Dur(us)':>9} | {'EffBW(GB/s)':>11} | {'Speedup vs V3.2(128K)':>21}"
    )
    print(header, flush=True)
    print('-' * len(header), flush=True)

    v32_ref = {}
    pmu_rows = []

    for b in args.batches:
        for label, s_raw, m, topk in configs:
            s_comp = s_raw // m
            do_prof = args.profile and (b == args.batches[0])
            tag = f'{label}_b{b}'
            try:
                res = bench_indexer_case(
                    torch, torch_npu, device, dtype,
                    batch=b, s_comp=s_comp, topk=topk,
                    h_i=args.indexer_heads, d_i=args.indexer_dim,
                    warmup=args.warmup, repeat=args.repeat,
                    do_profile=do_prof, tag=tag,
                )
            except Exception as exc:
                print(f"{label:<18} | {b:>3d} | {s_raw:>7d} | {m:>2d} | {s_comp:>6d} | {topk:>4d} | FAILED: {exc}", flush=True)
                continue

            if label == 'V3.2_DSA_128K':
                v32_ref[b] = res['event_median_us']
            sp = f"{v32_ref[b] / res['event_median_us']:.2f}x" if b in v32_ref else '-'
            print(
                f"{label:<18} | {b:>3d} | {s_raw:>7d} | {m:>2d} | {s_comp:>6d} | {topk:>4d} | "
                f"{res['k_mb']:>7.1f} | {res['event_median_us']:>9.2f} | {res['eff_k_bw_gbps']:>11.1f} | {sp:>21}",
                flush=True,
            )
            entry = {
                'config': label, 'batch': b, 's_raw': s_raw, 'm': m, 's_comp': s_comp, 'topk': topk,
                **res,
            }
            results['runs'].append(entry)
            if res['pmu']:
                pmu_rows.append((tag, res['pmu']))
        print('-' * len(header), flush=True)

    if pmu_rows:
        print(f"\n=== PipeUtilization PMU Summary (B={args.batches[0]}) ===", flush=True)
        ph = f"{'Case':<24} | {'Dur(us)':>9} | {'AIC_MAC':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7} | {'AIV_MT3':>7}"
        print(ph, flush=True)
        print('-' * len(ph), flush=True)
        for tag, p in pmu_rows:
            print(
                f"{tag:<24} | {str(p['dur_us']):>9} | {str(p['aic_mac']):>7} | {str(p['aic_mte2']):>7} | "
                f"{str(p['fixp']):>6} | {str(p['aiv_vec']):>7} | {str(p['aiv_mte2']):>7} | {str(p['aiv_mte3']):>7}",
                flush=True,
            )

    args.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

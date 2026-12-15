"""Capture hardware memory/L2/L1/L0/UB metrics AND AIC+AIV simulator pipeline timeline
for official fused torch_npu.npu_grouped_matmul_swiglu_quant on Ascend 910B.

Part 1 (real NPU, fast): collects AiCMetrics groups (PipeUtilization, Memory, MemoryL0, MemoryUB, L2Cache)
  via torch_npu.profiler and prints all L2 Cache, AIC L1/L0, and AIV UB utilization metrics.
Part 2 (optional --run-sim): runs msprof op simulator on a compact shape (default E=4, M=32, K=2048, I=1024)
  to export a clean 1-AIC + 2-AIV Perfetto timeline JSON and time-series buffer activity curves.
"""

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path


SIM_DRIVER = r"""
import json
import math
import torch
import torch_npu

cfg = json.loads(__CFG_JSON__)
device = torch.device('npu:0')
torch.npu.set_device(device)
torch.npu.config.allow_internal_format = True

e = cfg['e']
m_tot = cfg['m']
k = cfg['k']
n2 = 2 * cfg['i']

w_nd = torch.randint(-32, 32, (e, k, n2), dtype=torch.int8, device=device)
w_nz = torch_npu.npu_format_cast(w_nd.contiguous(), 29)
w_scale = torch.full((e, n2), 0.005, dtype=torch.float32, device=device)
counts = torch.full((e,), m_tot // e, dtype=torch.int64, device=device)
counts[0] += m_tot - int(counts.sum().item())
cumsum = torch.cumsum(counts, dim=0).to(torch.int64)
x_bf16 = torch.randn(m_tot, k, dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(k))
x_q, x_scale = torch_npu.npu_dynamic_quant(x_bf16)

with torch.inference_mode():
    out = torch_npu.npu_grouped_matmul_swiglu_quant(x_q, w_nz, cumsum, w_scale, x_scale)
    torch.npu.synchronize()
print('SIM_DONE', tuple(out[0].shape), flush=True)
"""


def read_first_kernel_row(csv_path: Path):
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            name = r.get('Name') or r.get('Op Name') or ''
            if 'GroupedMatmulSwigluQuant' in name or 'SwigluQuant' in name:
                return r
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
        return rows[0] if rows else {}


def run_pmu_metrics(torch, torch_npu, args, device):
    e, k, n2, m_tot = args.num_experts, args.hidden_size, 2 * args.intermediate_size, args.total_tokens
    torch.manual_seed(args.seed)
    w_nd = torch.randint(-32, 32, (e, k, n2), dtype=torch.int8, device=device)
    w_nz = torch_npu.npu_format_cast(w_nd.contiguous(), 29)
    w_scale = torch.full((e, n2), 0.005, dtype=torch.float32, device=device)
    rng = torch.Generator().manual_seed(args.seed)
    assign = torch.randint(0, e, (m_tot,), generator=rng)
    counts = torch.bincount(assign, minlength=e).to(torch.int64).to(device)
    cumsum = torch.cumsum(counts, dim=0).to(torch.int64)
    x_bf16 = torch.randn(m_tot, k, dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(k))
    x_q, x_scale = torch_npu.npu_dynamic_quant(x_bf16)

    def call():
        return torch_npu.npu_grouped_matmul_swiglu_quant(x_q, w_nz, cumsum, w_scale, x_scale)

    with torch.inference_mode():
        for _ in range(3):
            call()
        torch.npu.synchronize()

    aic_enum = getattr(torch_npu.profiler, 'AiCMetrics', None) or getattr(torch_npu.profiler, 'AiCoreMetrics')
    metric_names = ['PipeUtilization', 'Memory', 'MemoryL0', 'MemoryUB', 'L2Cache']
    collected = {}

    for mname in metric_names:
        metric_val = getattr(aic_enum, mname, None)
        if metric_val is None:
            print(f'[pmu] Skipping unavailable metric group: {mname}', flush=True)
            continue
        pdir = args.out_dir / f'pmu_{mname}_{time.strftime("%H%M%S")}'
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=metric_val,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            l2_cache=(mname == 'L2Cache'),
        )
        with torch.inference_mode():
            with torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                experimental_config=exp_cfg,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
            ):
                call()
                torch.npu.synchronize()
        csvs = sorted(pdir.rglob('kernel_details.csv'))
        if csvs:
            row = read_first_kernel_row(csvs[0])
            # Keep all non-empty numeric/interesting memory & cache columns
            interesting = {
                col: val for col, val in row.items()
                if val not in ('', 'N/A', None)
                and any(
                    tok in col.lower()
                    for tok in ('dur', 'l2', 'l1', 'l0', 'ub', 'mte', 'fixp', 'mac', 'vec', 'bw', 'hit', 'ratio', 'read', 'write', 'main_mem')
                )
            }
            collected[mname] = interesting
            print(f'\n=== PMU [{mname}] (E={e}, M={m_tot}, K={k}, 2I={n2}) ===', flush=True)
            for col, val in interesting.items():
                print(f'  {col:<38s}: {val}', flush=True)

    return collected


def parse_sim_and_curves(sim_dir: Path, out_dir: Path, bin_us: float):
    lanes = {
        'CUBE': 'Matrix (AIC Cube)',
        'VECTOR': 'Vector (AIV)',
        'MTE1': 'AIC L1->L0 (MTE1)',
        'MTE2': 'GM/L2->Buf (MTE2)',
        'MTE3': 'UB->GM/L2 (MTE3)',
        'FIXP': 'L0C->L2/GM (FIXP)',
    }
    groups = defaultdict(list)
    for path in sorted(sim_dir.rglob('trace.json')):
        m = re.fullmatch(r'core(\d+)\.((?:cube|vec)core\d+)', path.parent.name)
        if not m or not path.stat().st_size:
            continue
        raw = json.loads(path.read_text(encoding='utf-8'))
        events = raw if isinstance(raw, list) else raw.get('traceEvents', [])
        pipes = {
            e['pid']: e['args']['name']
            for e in events
            if e.get('ph') == 'M' and e.get('name') == 'process_name'
        }
        kept = []
        for e in events:
            pipe = pipes.get(e.get('pid'))
            if e.get('ph') != 'X' or pipe not in lanes or e.get('dur', 0) <= 0:
                continue
            if e['name'].upper().startswith(('WAIT', 'SET_FLAG', 'BAR', 'PIPE_BAR')):
                continue
            kept.append((pipe, lanes[pipe], e))
        if kept:
            groups[int(m[1])].append((m[2], kept))

    # Pick the busiest core group that has both cubecore and veccore
    candidates = [
        c for c, g in groups.items()
        if any('cube' in sc for sc, _ in g) and any('vec' in sc for sc, _ in g)
    ]
    if not candidates:
        candidates = list(groups.keys())
    if not candidates:
        raise RuntimeError(f'No simulator traces found under {sim_dir}')

    core = max(candidates, key=lambda c: sum(len(evs) for _, evs in groups[c]))
    start = min(e['ts'] for _, evs in groups[core] for _, _, e in evs)
    end = max(e['ts'] + e['dur'] for _, evs in groups[core] for _, _, e in evs)
    total_us = end - start

    # 1. Build clean non-overlapping Perfetto trace for core{core} (1 AIC + 2 AIV)
    trace = []
    # Also accumulate intervals for 4 time-series curves:
    #   - L2/GM Exchange (AIC MTE2 + AIC FIXP + AIV MTE2 + AIV MTE3)
    #   - AIC Private Buffer (L1/L0 via AIC MTE2 + MTE1 + CUBE + FIXP)
    #   - AIV Private Buffer (UB via AIV MTE2 + VECTOR + MTE3)
    series_ivs = {
        'L2_GM_Traffic_AIC_MTE2': [],
        'L2_Relay_AIC_FIXP': [],
        'AIC_Buffer_L1_L0': [],
        'AIC_Cube_Compute': [],
        'AIV_Buffer_UB': [],
        'AIV_Vector_Compute': [],
    }

    for pid, (subcore, evs) in enumerate(sorted(groups[core]), 1):
        trace.append({
            'ph': 'M', 'name': 'process_name', 'pid': pid, 'tid': 0,
            'args': {'name': f'core{core:02d}.{subcore}'},
        })
        is_cube = 'cube' in subcore
        # Preserve original (lane, pid, tid) so Perfetto never sees overlapping X events on one track
        tracks = {}
        for pipe, lname, e in evs:
            key = (lname, e['pid'], e['tid'])
            if key not in tracks:
                tracks[key] = len(tracks) + 1
                trace.append({
                    'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': tracks[key],
                    'args': {'name': f'{lname} #{e["tid"]}'},
                })
            ts0 = e['ts'] - start
            dur = e['dur']
            trace.append(dict(e, pid=pid, tid=tracks[key], ts=ts0))

            iv = (ts0, ts0 + dur)
            if is_cube:
                if pipe == 'MTE2':
                    series_ivs['L2_GM_Traffic_AIC_MTE2'].append(iv)
                    series_ivs['AIC_Buffer_L1_L0'].append(iv)
                elif pipe == 'MTE1':
                    series_ivs['AIC_Buffer_L1_L0'].append(iv)
                elif pipe == 'FIXP':
                    series_ivs['L2_Relay_AIC_FIXP'].append(iv)
                    series_ivs['AIC_Buffer_L1_L0'].append(iv)
                elif pipe == 'CUBE':
                    series_ivs['AIC_Cube_Compute'].append(iv)
            else:
                if pipe in ('MTE2', 'MTE3'):
                    series_ivs['AIV_Buffer_UB'].append(iv)
                elif pipe == 'VECTOR':
                    series_ivs['AIV_Vector_Compute'].append(iv)
                    series_ivs['AIV_Buffer_UB'].append(iv)

    trace_path = out_dir / f'gmm_swiglu_quant_core{core:02d}_mix_pipeline.json'
    trace_path.write_text(json.dumps({'traceEvents': trace, 'displayTimeUnit': 'ns'}), encoding='utf-8')

    # 2. Compute binned utilization time-series (0..100%) across [0, total_us]
    n_bins = max(1, int(math.ceil(total_us / bin_us)))

    def bin_utilization(intervals):
        if not intervals:
            return [0.0] * n_bins
        intervals = sorted(intervals)
        # Merge overlapping intervals first
        merged = []
        s, e = intervals[0]
        for ns, ne in intervals[1:]:
            if ns <= e:
                e = max(e, ne)
            else:
                merged.append((s, e))
                s, e = ns, ne
        merged.append((s, e))

        out = []
        for b in range(n_bins):
            b0 = b * bin_us
            b1 = min((b + 1) * bin_us, total_us)
            width = max(b1 - b0, 1e-9)
            busy = 0.0
            for ms, me in merged:
                if me <= b0:
                    continue
                if ms >= b1:
                    break
                busy += min(me, b1) - max(ms, b0)
            out.append(round(100.0 * busy / width, 2))
        return out

    curves = {
        'core': core,
        'total_us': round(total_us, 3),
        'bin_us': bin_us,
        'time_us': [round((b + 0.5) * bin_us, 3) for b in range(n_bins)],
        'utilization_pct': {k: bin_utilization(v) for k, v in series_ivs.items()},
    }
    curves_path = out_dir / f'gmm_swiglu_quant_core{core:02d}_buffer_curves.json'
    curves_path.write_text(json.dumps(curves, indent=2), encoding='utf-8')

    print(f'\n[sim] Saved 1-AIC + 2-AIV Perfetto timeline: {trace_path}', flush=True)
    print(f'[sim] Saved buffer utilization time-series:  {curves_path} ({n_bins} bins @ {bin_us} us)', flush=True)

    # Try plotting PNG if matplotlib is installed
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        t = curves['time_us']
        u = curves['utilization_pct']
        fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
        axes[0].plot(t, u['L2_GM_Traffic_AIC_MTE2'], label='GM/L2 -> AIC L1 (MTE2)', lw=1.6)
        axes[0].plot(t, u['L2_Relay_AIC_FIXP'], label='AIC L0C -> L2 Relay (FIXP)', lw=1.6)
        axes[0].set_ylabel('Active %')
        axes[0].set_title(f'GroupedMatmulSwigluQuant (core{core:02d}) — L2/GM Exchange, AIC Buffer & AIV UB Curves')
        axes[0].legend(loc='upper right')
        axes[0].grid(alpha=0.3)

        axes[1].plot(t, u['AIC_Buffer_L1_L0'], label='AIC Private Buffer (L1/L0 active)', lw=1.6, color='tab:orange')
        axes[1].plot(t, u['AIC_Cube_Compute'], label='AIC Cube Compute (MMAD)', lw=1.4, ls='--', color='tab:red')
        axes[1].set_ylabel('Active %')
        axes[1].legend(loc='upper right')
        axes[1].grid(alpha=0.3)

        axes[2].plot(t, u['AIV_Buffer_UB'], label='AIV Private Buffer (UB active)', lw=1.6, color='tab:green')
        axes[2].plot(t, u['AIV_Vector_Compute'], label='AIV Vector Compute (SwiGLU+Quant)', lw=1.4, ls='--', color='tab:blue')
        axes[2].set_ylabel('Active %')
        axes[2].set_xlabel('Time (us)')
        axes[2].legend(loc='upper right')
        axes[2].grid(alpha=0.3)

        plt.tight_layout()
        png_path = out_dir / f'gmm_swiglu_quant_core{core:02d}_buffer_curves.png'
        plt.savefig(png_path, dpi=150)
        print(f'[sim] Saved buffer utilization PNG plot:     {png_path}', flush=True)
    except Exception as exc:
        print(f'[sim] Skipped PNG plot (matplotlib unavailable: {exc}); copy {curves_path} back to plot locally.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-experts', type=int, default=64)
    parser.add_argument('--total-tokens', type=int, default=128)
    parser.add_argument('--hidden-size', type=int, default=7168)
    parser.add_argument('--intermediate-size', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--run-sim', action='store_true',
                        help='Also run msprof op simulator to export AIC+AIV pipeline trace & buffer curves')
    parser.add_argument('--sim-experts', type=int, default=4)
    parser.add_argument('--sim-tokens', type=int, default=32)
    parser.add_argument('--sim-k', type=int, default=2048)
    parser.add_argument('--sim-i', type=int, default=1024)
    parser.add_argument('--bin-us', type=float, default=0.5, help='time-bin width in us for utilization curves')
    parser.add_argument('--out-dir', type=Path, default=Path('gmm_swiglu_quant_mem_profile'))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True

    pmu_data = run_pmu_metrics(torch, torch_npu, args, device)
    (args.out_dir / 'pmu_memory_summary.json').write_text(json.dumps(pmu_data, indent=2), encoding='utf-8')
    print(f'\n[pmu] Saved {args.out_dir / "pmu_memory_summary.json"}', flush=True)

    if args.run_sim:
        import acl
        soc = acl.get_soc_name()
        sim_dir = args.out_dir / 'msprof_sim'
        if sim_dir.exists():
            shutil.rmtree(sim_dir)
        cfg = json.dumps({'e': args.sim_experts, 'm': args.sim_tokens, 'k': args.sim_k, 'i': args.sim_i})
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as f:
            f.write(SIM_DRIVER.replace('__CFG_JSON__', repr(cfg)))
            driver_path = Path(f.name)
        try:
            cmd = [
                'msprof', 'op', 'simulator',
                f'--soc-version={soc}',
                '--kernel-name=GroupedMatmulSwigluQuant|SwigluQuant',
                '--launch-count=1',
                f'--output={sim_dir}',
                sys.executable, '-u', str(driver_path),
            ]
            print('\n[sim] running:', ' '.join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        finally:
            driver_path.unlink(missing_ok=True)
        parse_sim_and_curves(sim_dir, args.out_dir, args.bin_us)


if __name__ == '__main__':
    raise SystemExit(main())

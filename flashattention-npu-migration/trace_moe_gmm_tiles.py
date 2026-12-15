"""Export an all-AIC-core (core0..core23) msprof op simulator timeline for skewed MoE GroupedMatmul.

Visualizes how CANN GroupedMatmulV5 splits skewed experts (e.g. hot expert M=64, cold experts M=1..4,
empty experts M=0) into uniform tiles and distributes them across all 24 AIC cores on Ascend 910B.

Run on the NPU host:
  python -u trace_moe_gmm_tiles.py --output gmm_skewed_all_aic_tiles.json
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

DRIVER_CODE = r"""
import json
import torch
import torch_npu

cfg = json.loads(__CFG_JSON__)
device = torch.device('npu:0')
torch.npu.set_device(device)
dtype = torch.bfloat16

group_list_py = cfg['group_list']
total_tokens = sum(group_list_py)
num_experts = len(group_list_py)
k = cfg['k']
n = cfg['n']

x = torch.randn(total_tokens, k, dtype=dtype, device=device)
w = torch.randn(num_experts, k, n, dtype=dtype, device=device)
group_list = torch.tensor(group_list_py, dtype=torch.int64, device=device)

with torch.inference_mode():
    out = torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[w],
        bias=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
    )[0]
    torch.npu.synchronize()

print(f"GMM_DONE shape={tuple(out.shape)} finite={bool(torch.isfinite(out.cpu().float()).all())}", flush=True)
"""


def parse_all_aic_traces(sim_dir: Path, output_path: Path):
    lanes = {
        'CUBE': 'Matrix',
        'MTE1': 'Move MTE1',
        'MTE2': 'Move MTE2',
        'FIXP': 'Move FIXP',
    }
    cores = {}
    for path in sorted(sim_dir.rglob('trace.json')):
        match = re.fullmatch(r'core(\d+)\.(cubecore\d+)', path.parent.name)
        if not match or not path.stat().st_size:
            continue
        core_id = int(match[1])
        subcore = match[2]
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
            kept.append((lanes[pipe], e))
        if kept:
            cores[(core_id, subcore)] = kept

    if not cores:
        raise RuntimeError(f'No cubecore trace.json events found under {sim_dir}')

    global_start = min(e['ts'] for evs in cores.values() for _, e in evs)
    trace = []
    stats_rows = []

    for pid, ((core_id, subcore), evs) in enumerate(sorted(cores.items()), 1):
        trace.append({
            'ph': 'M', 'name': 'process_name', 'pid': pid, 'tid': 0,
            'args': {'name': f'core{core_id:02d}.{subcore}'},
        })
        tracks = {}
        mmad_cnt = 0
        fixp_cnt = 0
        mte2_cnt = 0
        t_min = min(e['ts'] for _, e in evs)
        t_max = max(e['ts'] + e['dur'] for _, e in evs)
        for lane, e in evs:
            uname = e['name'].upper()
            if lane == 'Matrix' or 'MMAD' in uname:
                mmad_cnt += 1
            elif lane == 'Move FIXP':
                fixp_cnt += 1
            elif lane == 'Move MTE2':
                mte2_cnt += 1

            # Group by lane name so each core has 4 clean tracks: Matrix, Move MTE2, Move MTE1, Move FIXP
            if lane not in tracks:
                tracks[lane] = len(tracks) + 1
                trace.append({
                    'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': tracks[lane],
                    'args': {'name': lane},
                })
            trace.append(dict(e, pid=pid, tid=tracks[lane], ts=e['ts'] - global_start))

        stats_rows.append({
            'core': f'core{core_id:02d}.{subcore}',
            'start_us': t_min - global_start,
            'end_us': t_max - global_start,
            'span_us': t_max - t_min,
            'mte2_ops': mte2_cnt,
            'mmad_ops': mmad_cnt,
            'fixp_tiles': fixp_cnt,
        })

    output_path.write_text(json.dumps({'traceEvents': trace, 'displayTimeUnit': 'ns'}), encoding='utf-8')

    print(f'\n=== All-AIC Tile Distribution Summary ({len(stats_rows)} active AIC cores) ===', flush=True)
    header = f"{'Core':<16} | {'Start(us)':>9} | {'End(us)':>9} | {'Span(us)':>9} | {'MTE2':>6} | {'MMAD':>6} | {'FIXP_Tiles':>10}"
    print(header, flush=True)
    print('-' * len(header), flush=True)
    for r in stats_rows:
        print(
            f"{r['core']:<16} | {r['start_us']:>9.2f} | {r['end_us']:>9.2f} | {r['span_us']:>9.2f} | "
            f"{r['mte2_ops']:>6d} | {r['mmad_ops']:>6d} | {r['fixp_tiles']:>10d}",
            flush=True,
        )

    spans = [r['span_us'] for r in stats_rows]
    tiles = [r['fixp_tiles'] for r in stats_rows]
    print(
        f"\nLoad balance: active_cores={len(stats_rows)}  "
        f"span min/med/max={min(spans):.2f}/{statistics.median(spans):.2f}/{max(spans):.2f} us "
        f"(max/min={max(spans) / max(min(spans), 1e-6):.2f}x)  "
        f"fixp_tiles min/max={min(tiles)}/{max(tiles)}",
        flush=True,
    )
    print(f'Saved Perfetto trace (all AIC cores): {output_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--group-list', type=int, nargs='+',
        default=[64, 16, 4, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        help='Per-expert token counts (default: heavily skewed 16 local experts, 1 hot M=64, 10 empty M=0)',
    )
    parser.add_argument('--k', type=int, default=2048, help='input hidden dim (use 7168 for full DeepSeek shape)')
    parser.add_argument('--n', type=int, default=1024, help='output dim (use 4096 for full DeepSeek w13)')
    parser.add_argument('--sim-dir', type=Path, help='optional existing msprof simulator output dir (skip re-running sim)')
    parser.add_argument('--output', type=Path, default=Path('gmm_skewed_all_aic_tiles.json'))
    args = parser.parse_args()

    if args.sim_dir:
        parse_all_aic_traces(args.sim_dir, args.output)
        return

    import acl
    soc = acl.get_soc_name()
    sim_dir = Path(f"gmm_tiles_sim_{args.k}x{args.n}")
    if sim_dir.exists():
        import shutil
        shutil.rmtree(sim_dir)

    cfg = json.dumps({'group_list': args.group_list, 'k': args.k, 'n': args.n})
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(DRIVER_CODE.replace('__CFG_JSON__', repr(cfg)))
        driver_path = Path(f.name)

    try:
        cmd = [
            'msprof', 'op', 'simulator',
            f'--soc-version={soc}',
            '--kernel-name=GroupedMatmul|grouped_matmul',
            '--launch-count=1',
            f'--output={sim_dir}',
            sys.executable, '-u', str(driver_path),
        ]
        print(f'[sim] soc={soc} group_list={args.group_list} K={args.k} N={args.n}', flush=True)
        print('[sim] running:', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        driver_path.unlink(missing_ok=True)

    parse_all_aic_traces(sim_dir, args.output)


if __name__ == '__main__':
    raise SystemExit(main())

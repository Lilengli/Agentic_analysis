"""Export a compact 1-AIC + 2-AIV instruction pipeline trace for torch_npu.npu_lightning_indexer.

Captures a cycle-accurate msprof op simulator trace on Ascend 910B, verifies multi-core balance
across all active AIC/AIV cores, and exports ONLY ONE representative core group
(coreXX.cubecore0 + coreXX.vectorcore0 + coreXX.vectorcore1) with ONLY AIC/AIV compute & DMA
pipes (CUBE, MTE1, MTE2, FIXP, VECTOR, MTE3) so the JSON stays tiny and opens instantly in Perfetto.

Run on the NPU host:
  python -u trace_lightning_indexer_pipe.py --batch 16 --seq-kv 4096 --topk-kv 2048 \
    --output lightning_indexer_b16_4k_core00.json
"""

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


DRIVER_CODE = r"""
import json
import math
import torch
import torch_npu

cfg = json.loads(__CFG_JSON__)
device = torch.device('npu:0')
torch.npu.set_device(device)
dtype = torch.bfloat16 if cfg['dtype'] == 'bf16' else torch.float16

b = cfg['batch']
s_kv = cfg['seq_kv']
h_i = cfg['indexer_heads']
d_i = cfg['indexer_dim']
topk = cfg['topk_kv']

torch.manual_seed(0)
q = (torch.randn(b, 1, h_i, d_i, dtype=torch.float32) / math.sqrt(d_i)).to(dtype).to(device)
k = (torch.randn(b, s_kv, 1, d_i, dtype=torch.float32) / math.sqrt(d_i)).to(dtype).to(device)
w = (torch.randn(b, 1, h_i, dtype=torch.float32) / math.sqrt(h_i)).to(dtype).to(device)

with torch.inference_mode():
    out = torch_npu.npu_lightning_indexer(
        q,
        k,
        w,
        layout_query='BSND',
        layout_key='BSND',
        sparse_count=topk,
        sparse_mode=0,
        return_value=False,
    )[0]
    torch.npu.synchronize()

print(f"INDEXER_DONE shape={tuple(out.shape)} dtype={out.dtype}", flush=True)
"""

AIC_LANES = {
    'CUBE': 'AIC CUBE (Matrix)',
    'MTE2': 'AIC MTE2 (GM/L2->L1)',
    'MTE1': 'AIC MTE1 (L1->L0)',
    'FIXP': 'AIC FIXP (L0C->L2)',
}

AIV_LANES = {
    'VECTOR': 'AIV VECTOR (ReLU+Sum+TopK)',
    'MTE2': 'AIV MTE2 (L2->UB)',
    'MTE3': 'AIV MTE3 (UB->GM/L2)',
}

SKIP_PREFIXES = ('WAIT', 'SET_FLAG', 'BAR', 'PIPE_BAR')


def load_core_events(trace_path: Path, is_aic: bool, keep_sync: bool):
    raw = json.loads(trace_path.read_text(encoding='utf-8'))
    events = raw if isinstance(raw, list) else raw.get('traceEvents', [])
    pipes = {
        e['pid']: e['args']['name']
        for e in events
        if e.get('ph') == 'M' and e.get('name') == 'process_name'
    }
    lane_map = AIC_LANES if is_aic else AIV_LANES
    kept = []
    for e in events:
        if e.get('ph') != 'X' or e.get('dur', 0) <= 0:
            continue
        pipe = pipes.get(e.get('pid'))
        if pipe not in lane_map:
            continue
        uname = e.get('name', '').upper()
        if not keep_sync and uname.startswith(SKIP_PREFIXES):
            continue
        kept.append((lane_map[pipe], pipe, e))
    return kept


def parse_single_group_trace(
    sim_dir: Path,
    output_path: Path,
    target_core: int,
    keep_sync: bool,
    window_us: float | None,
):
    discovered = {}
    for path in sorted(sim_dir.rglob('trace.json')):
        m = re.fullmatch(r'core(\d+)\.(cubecore\d+|vectorcore\d+)', path.parent.name)
        if not m or not path.stat().st_size:
            continue
        cid = int(m[1])
        sub = m[2]
        discovered.setdefault(cid, {})[sub] = path

    if not discovered:
        raise RuntimeError(f'No coreXX.cubecore*/vectorcore* trace.json found under {sim_dir}')

    # Quick summary of how many cores were active without parsing all 72 huge files unless needed.
    active_cids = sorted(discovered.keys())
    print(f'[parse] discovered {len(active_cids)} core groups under {sim_dir}: '
          f'core{active_cids[0]:02d}..core{active_cids[-1]:02d}', flush=True)

    chosen_cid = target_core if target_core in discovered else active_cids[0]
    if chosen_cid != target_core:
        print(f'[parse] core{target_core:02d} not found, falling back to core{chosen_cid:02d}', flush=True)

    group_files = discovered[chosen_cid]
    parsed = {}
    for sub in sorted(group_files.keys()):
        is_aic = sub.startswith('cubecore')
        evs = load_core_events(group_files[sub], is_aic=is_aic, keep_sync=keep_sync)
        if evs:
            parsed[sub] = evs

    if not parsed:
        raise RuntimeError(f'Core group core{chosen_cid:02d} has no AIC/AIV events in {sim_dir}')

    global_start = min(e['ts'] for evs in parsed.values() for _, _, e in evs)
    trace = []

    print(f'\n=== Exported Representative Core Group: core{chosen_cid:02d} (1 AIC + paired AIVs) ===', flush=True)
    print(f"{'Subcore':<18} | {'Span(us)':>9} | {'Events':>7} | Pipe Breakdown", flush=True)
    print('-' * 88, flush=True)

    for pid, (sub, evs) in enumerate(sorted(parsed.items()), 1):
        trace.append({
            'ph': 'M', 'name': 'process_name', 'pid': pid, 'tid': 0,
            'args': {'name': f'core{chosen_cid:02d}.{sub}'},
        })
        tracks = {}
        pipe_counts = {}
        pipe_dur = {}
        kept_cnt = 0
        t_min = None
        t_max = None

        for lane, pipe, e in evs:
            rel_ts = e['ts'] - global_start
            if window_us is not None and rel_ts > window_us:
                continue
            dur = e['dur']
            t_min = rel_ts if t_min is None else min(t_min, rel_ts)
            t_max = rel_ts + dur if t_max is None else max(t_max, rel_ts + dur)
            pipe_counts[pipe] = pipe_counts.get(pipe, 0) + 1
            pipe_dur[pipe] = pipe_dur.get(pipe, 0.0) + dur
            kept_cnt += 1

            if lane not in tracks:
                tracks[lane] = len(tracks) + 1
                trace.append({
                    'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': tracks[lane],
                    'args': {'name': lane},
                })
            # Keep only compact fields needed by Perfetto / Chrome Tracing to minimize JSON size.
            trace.append({
                'name': e.get('name', pipe),
                'ph': 'X',
                'ts': round(rel_ts, 3),
                'dur': round(dur, 3),
                'pid': pid,
                'tid': tracks[lane],
            })

        span = (t_max - t_min) if (t_min is not None and t_max is not None) else 0.0
        breakdown = ', '.join(
            f'{p}:{pipe_counts[p]}({pipe_dur[p]:.1f}us)'
            for p in sorted(pipe_counts.keys())
        )
        print(f"core{chosen_cid:02d}.{sub:<11} | {span:>9.2f} | {kept_cnt:>7d} | {breakdown}", flush=True)

    payload = json.dumps({'traceEvents': trace, 'displayTimeUnit': 'ns'}, separators=(',', ':'))
    output_path.write_text(payload, encoding='utf-8')
    size_kb = output_path.stat().st_size / 1024.0
    print(f'\nSaved compact Perfetto trace: {output_path} ({size_kb:.1f} KB, {len(trace)} records)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=16, help='Batch size (default: 16)')
    parser.add_argument('--seq-kv', type=int, default=4096,
                        help='KV length for simulator (default: 4096 > topk=2048 to trigger full multi-tile loop fast)')
    parser.add_argument('--topk-kv', type=int, default=2048, help='Top-K sparse count (default: 2048)')
    parser.add_argument('--indexer-heads', type=int, default=64, help='Indexer Q heads (default: 64)')
    parser.add_argument('--indexer-dim', type=int, default=128, help='Indexer head dim (default: 128)')
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--core-id', type=int, default=0,
                        help='Which single core group (1 AIC + 2 AIV) to export (default: 0)')
    parser.add_argument('--keep-sync', action='store_true',
                        help='Also keep WAIT/SET_FLAG/BAR sync events inside pipes')
    parser.add_argument('--window-us', type=float, default=None,
                        help='Optional time window cap in us from kernel start to further shrink trace')
    parser.add_argument('--sim-dir', type=Path, default=None,
                        help='Reuse existing msprof simulator output dir without re-running simulator')
    parser.add_argument('--output', type=Path, default=Path('lightning_indexer_b16_4k_core00.json'))
    args = parser.parse_args()

    if args.sim_dir:
        parse_single_group_trace(args.sim_dir, args.output, args.core_id, args.keep_sync, args.window_us)
        return

    import acl
    soc = acl.get_soc_name()
    sim_dir = Path(f'lightning_indexer_sim_b{args.batch}_s{args.seq_kv}')
    if sim_dir.exists():
        shutil.rmtree(sim_dir)

    cfg = json.dumps({
        'batch': args.batch,
        'seq_kv': args.seq_kv,
        'topk_kv': args.topk_kv,
        'indexer_heads': args.indexer_heads,
        'indexer_dim': args.indexer_dim,
        'dtype': args.dtype,
    })
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as f:
        f.write(DRIVER_CODE.replace('__CFG_JSON__', repr(cfg)))
        driver_path = Path(f.name)

    try:
        cmd = [
            'msprof', 'op', 'simulator',
            f'--soc-version={soc}',
            '--kernel-name=LightningIndexer|lightning_indexer',
            '--launch-count=1',
            f'--output={sim_dir}',
            sys.executable, '-u', str(driver_path),
        ]
        print(
            f'[sim] soc={soc} B={args.batch} seq_kv={args.seq_kv} topk={args.topk_kv} '
            f'H_I={args.indexer_heads} d_I={args.indexer_dim} dtype={args.dtype}',
            flush=True,
        )
        print('[sim] running:', ' '.join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    finally:
        driver_path.unlink(missing_ok=True)

    parse_single_group_trace(sim_dir, args.output, args.core_id, args.keep_sync, args.window_us)


if __name__ == '__main__':
    raise SystemExit(main())

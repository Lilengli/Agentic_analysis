"""OOD Dynamic-Shape & Context-Length Robustness Sweep on Ascend 910B2C.

Tests whether Round-14 Agent-generated Ascend C kernels (tuned specifically for
B=16, KV=2048, E=64, FP16) generalize without recompilation or retuning across:
  - Unseen Batch sizes: B=1 (ultra-sparse MoE, 56 empty experts), B=7 (prime/unaligned),
    B=16 (in-distribution), B=64 (high-throughput decode), B=256 (prefill-like)
  - Unseen Context lengths: KV=512, KV=2048 (ID), KV=8192 (8K), KV=32768 (32K)
  - Unaligned tail stress test: B=13, KV=1333 (prime batch + non-128-multiple KV tail)

Run on Ascend 910B2C:
  python -u npubench_deepseek_gen/benchmark_dynamic_shape_robustness.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SWEEP_CASES = [
    # (tag, batch, seq_kv, num_experts, topk)
    ('B1_KV2048_SparseMoE',    1,  2048, 64, 8),
    ('B7_KV2048_PrimeBatch',   7,  2048, 64, 8),
    ('B16_KV2048_Tuned_ID',   16,  2048, 64, 8),
    ('B64_KV2048_LargeBatch', 64,  2048, 64, 8),
    ('B256_KV2048_PrefillM', 256,  2048, 64, 8),
    ('B16_KV512_ShortCtx',    16,   512, 64, 8),
    ('B16_KV8192_8KCtx',      16,  8192, 64, 8),
    ('B16_KV32768_32KCtx',    16, 32768, 64, 8),
    ('B13_KV1333_Unaligned',  13,  1333, 64, 8),
]


def summarize_case(tag: str, b: int, kv: int, json_path: Path):
    if not json_path.is_file():
        return {
            'tag': tag, 'batch': b, 'seq_kv': kv, 'status': 'FAIL',
            'ops_ok': 0, 'max_rel_err': None,
            'mla_gap': None, 'mm_gap': None, 'gmm_gap': None,
            'expert_us': None, 'gen_us': None, 'layer_gap': None,
            'failed_ops': ['ALL'],
        }
    data = json.loads(json_path.read_text(encoding='utf-8'))
    recs = data.get('records', [])
    ops_present = {r['op'] for r in recs}
    expected_ops = {'RmsNorm', 'SwiGlu', 'BasicMatmul', 'Mla', 'GroupedMatmulSliceM'}
    failed_ops = sorted(expected_ops - ops_present)

    def op_gap(op_name):
        sub = [r for r in recs if r['op'] == op_name]
        if not sub:
            return None
        e = sum(r['expert_layer_us'] for r in sub)
        g = sum(r['gen_layer_us'] for r in sub)
        return g / max(e, 1e-6)

    rels = [r['rel_err'] for r in recs if r.get('rel_err') is not None]
    max_rel = max(rels) if rels else None

    status = 'PASS'
    if failed_ops:
        status = f'CRASH({",".join(failed_ops)})'
    elif max_rel is not None and max_rel > 0.05:
        status = 'ACC_FAIL'

    return {
        'tag': tag,
        'batch': b,
        'seq_kv': kv,
        'status': status,
        'ops_ok': len(ops_present),
        'max_rel_err': max_rel,
        'mla_gap': op_gap('Mla'),
        'mm_gap': op_gap('BasicMatmul'),
        'gmm_gap': op_gap('GroupedMatmulSliceM'),
        'expert_us': data.get('total_expert_us'),
        'gen_us': data.get('total_gen_us'),
        'layer_gap': data.get('layer_gap_x'),
        'failed_ops': failed_ops,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--npubench-dir',
        type=Path,
        default=Path('/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench'),
    )
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/npubench_deepseek_all5'))
    parser.add_argument('--skip-compile', action='store_true',
                        help='Skip initial compilation if work-dir already contains compiled Round-14 .so files')
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeat', type=int, default=10)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('/tmp/dynamic_shape_robustness_sweep.json'))
    args = parser.parse_args()

    bench_script = Path(__file__).resolve().parent / 'benchmark_deepseek_layer_comparison.py'
    out_dir = Path('/tmp/dynamic_shape_sweep_cases')
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already compiled when user didn't pass --skip-compile
    already_compiled = args.skip_compile or (
        (args.work_dir / 'runs' / 'msopgen' / 'lvl3' / 'GMM' / 'Mla' / 'sample0').is_dir()
        and any((args.work_dir / 'runs').rglob('kernel_gen_ops*.so'))
    )

    rows = []
    for idx, (tag, b, kv, num_exp, topk) in enumerate(SWEEP_CASES):
        case_json = out_dir / f'{tag}.json'
        if case_json.exists():
            case_json.unlink()

        need_skip = already_compiled or (idx > 0)
        print(f'\n[{idx + 1}/{len(SWEEP_CASES)}] Running {tag} (B={b}, KV={kv}, E={num_exp}, topk={topk})...', flush=True)
        cmd = [
            sys.executable, '-u', str(bench_script),
            '--npubench-dir', str(args.npubench_dir),
            '--work-dir', str(args.work_dir),
            '--batch', str(b),
            '--seq-kv', str(kv),
            '--num-experts', str(num_exp),
            '--topk-experts', str(topk),
            '--warmup', str(args.warmup),
            '--repeat', str(args.repeat),
            '--device', str(args.device),
            '--output', str(case_json),
        ]
        if need_skip:
            cmd.append('--skip-compile')

        try:
            proc = subprocess.run(cmd, text=True, timeout=600)
            if proc.returncode != 0:
                print(f'  [WARN] {tag} exited with rc={proc.returncode}', flush=True)
        except subprocess.TimeoutExpired:
            print(f'  [TIMEOUT] {tag} exceeded 600s!', flush=True)

        row = summarize_case(tag, b, kv, case_json)
        rows.append(row)

    # Print executive summary table
    print('\n=== OOD Dynamic-Shape & Context-Length Robustness Sweep (Round-14 Agent Kernels vs Official Expert, FP16) ===', flush=True)
    hdr = (
        f'{"Case":<22} | {"Status":<10} | {"MaxRel":>8} | '
        f'{"Mla":>6} | {"Matmul":>6} | {"GMM":>6} | '
        f'{"Exp(us)":>9} | {"Gen(us)":>9} | {"LayerGap":>8}'
    )
    print(hdr, flush=True)
    print('-' * len(hdr), flush=True)
    for r in rows:
        rel_s = f'{r["max_rel_err"]:.2e}' if r['max_rel_err'] is not None else 'N/A'
        mla_s = f'{r["mla_gap"]:5.2f}x' if r['mla_gap'] is not None else '  FAIL'
        mm_s = f'{r["mm_gap"]:5.2f}x' if r['mm_gap'] is not None else '  FAIL'
        gmm_s = f'{r["gmm_gap"]:5.2f}x' if r['gmm_gap'] is not None else '  FAIL'
        exp_s = f'{r["expert_us"]:9.1f}' if r['expert_us'] is not None else '      N/A'
        gen_s = f'{r["gen_us"]:9.1f}' if r['gen_us'] is not None else '      N/A'
        gap_s = f'{r["layer_gap"]:7.2f}x' if r['layer_gap'] is not None else '     N/A'
        st_s = r['status'][:10]
        print(
            f'{r["tag"]:<22} | {st_s:<10} | {rel_s:>8} | '
            f'{mla_s:>6} | {mm_s:>6} | {gmm_s:>6} | '
            f'{exp_s:>9} | {gen_s:>9} | {gap_s:>8}',
            flush=True,
        )

    args.output.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'\nSaved full sweep JSON to: {args.output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

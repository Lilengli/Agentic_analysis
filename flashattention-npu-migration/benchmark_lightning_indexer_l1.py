"""A/B test larger L1 double-buffer (S2_BASIC_BLOCK=512, KEY_BUF_NUM=2, single 128KB MTE2)
vs stock CANN LightningIndexer on Ascend 910B.

Patches ONLY attention/lightning_indexer/op_kernel/arch22/lightning_indexer_service_cube.h:
  - Stock:   KEY_BUF_NUM=3, S2_BASIC_BLOCK=256, KeyNd2Nz issues 2x 32KB MTE2 per 256 tokens (4x per 512)
  - Patched: KEY_BUF_NUM=2, S2_BASIC_BLOCK=512, KeyNd2Nz issues 1x 128KB MTE2 per 512 tokens (4x fewer MTE2!)

Builds a custom vendor OPP package, verifies exact Top-K output match against stock CANN,
and compares latency + PipeUtilization PMU (including AIC_MTE2, AIC_MTE1, FIXP).

Run on the NPU host:
  python -u benchmark_lightning_indexer_l1.py \
    --op-source /tmp/sfa-cube-direct-yg2k2icb/ops-transformer \
    --cache-dir /tmp/li-l1-512-cache --profile
"""

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

VENDOR = 'li_l1_512'
CUBE_HDR = Path('attention/lightning_indexer/op_kernel/arch22/lightning_indexer_service_cube.h')

NEW_KEY_ND2NZ = """template <typename LIT>
__aicore__ inline void LightningIndexerServiceCube<LIT>::KeyNd2Nz(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                                    const LICommon::RunInfo &runInfo)
{
    uint64_t keyGmOffset = runInfo.tensorKeyOffset + s2GmOffset * constInfo_.headDim;
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = s2L1RealSize;
    nd2nzPara.dValue = constInfo_.headDim;
    nd2nzPara.srcDValue = constInfo_.headDim;
    nd2nzPara.dstNzC0Stride = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE);
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(keyL1_[(keyL1BufIdx_ % KEY_BUF_NUM) * KEY_BUFFER_OFFSET],
             keyGm_[keyGmOffset], nd2nzPara);
}"""

NEW_LOAD_KEY_L0B = """template <typename LIT>
__aicore__ inline void LightningIndexerServiceCube<LIT>::LoadKeyToL0b(uint64_t s2L1Offset,
                                                   uint64_t s2L1RealSize, uint64_t s2L0RealSize,
                                                   const LICommon::RunInfo &runInfo)
{
    uint64_t s2L1Aligned = CeilAlign(s2L1RealSize, (uint64_t)BLOCK_CUBE);
    uint64_t s2L0Blocks = CeilDiv(s2L0RealSize, (uint64_t)BLOCK_CUBE);
    uint64_t dBlocks = CeilDiv(constInfo_.headDim, (uint64_t)BLOCK_CUBE);
    uint64_t l1Base = (keyL1BufIdx_ % KEY_BUF_NUM) * KEY_BUFFER_OFFSET;
    uint64_t l0Base = (l0BufIdx_ % L0_BUF_NUM) * L0AB_BUFFER_OFFSET;
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = s2L0Blocks;
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    for (uint64_t dIdx = 0; dIdx < dBlocks; ++dIdx) {
        LoadData(keyL0_[l0Base + dIdx * s2L0Blocks * BLOCK_CUBE * BLOCK_CUBE],
                 keyL1_[l1Base + (dIdx * s2L1Aligned + s2L1Offset) * BLOCK_CUBE],
                 loadData2DParams);
    }
}"""


def patch_cube_header(path: Path, s2_l1: int, key_buf_num: int):
    src = path.read_text(encoding='utf-8')
    orig = src

    src, n1 = re.subn(
        r'(static\s+constexpr\s+uint64_t\s+KEY_BUF_NUM\s*=\s*)\d+;',
        rf'\g<1>{key_buf_num};',
        src,
        count=1,
    )
    src, n2 = re.subn(
        r'(static\s+constexpr\s+uint64_t\s+S2_BASIC_BLOCK\s*=\s*)\d+;',
        rf'\g<1>{s2_l1};',
        src,
        count=1,
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError(f'Failed to patch KEY_BUF_NUM/S2_BASIC_BLOCK in {path} (n1={n1}, n2={n2})')

    key_pat = re.compile(
        r'template\s*<typename\s+LIT>\s*'
        r'__aicore__\s+inline\s+void\s+LightningIndexerServiceCube<LIT>::KeyNd2Nz\([^)]*\)\s*\{.*?^\}',
        re.MULTILINE | re.DOTALL,
    )
    load_pat = re.compile(
        r'template\s*<typename\s+LIT>\s*'
        r'__aicore__\s+inline\s+void\s+LightningIndexerServiceCube<LIT>::LoadKeyToL0b\([^)]*\)\s*\{.*?^\}',
        re.MULTILINE | re.DOTALL,
    )
    src, n3 = key_pat.subn(NEW_KEY_ND2NZ, src, count=1)
    src, n4 = load_pat.subn(NEW_LOAD_KEY_L0B, src, count=1)
    if n3 != 1 or n4 != 1:
        raise RuntimeError(f'Failed to patch KeyNd2Nz/LoadKeyToL0b in {path} (n3={n3}, n4={n4})')
    if src == orig:
        raise RuntimeError('Patch produced no changes')
    path.write_text(src, encoding='utf-8')


def find_cached_loader(cache_dir: Path):
    install = cache_dir / 'opp'
    if not install.is_dir():
        return None
    loaders = sorted(install.glob(f'vendors/{VENDOR}*/bin/set_env.bash'))
    return loaders[0] if len(loaders) == 1 else None


def build_patched_package(cache_dir: Path, op_source: Path, s2_l1: int, key_buf_num: int, jobs: int):
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True)
    src_copy = cache_dir / 'ops-transformer'
    subprocess.run(['git', 'clone', '--depth=1', '--no-local', str(op_source.resolve(strict=True)), str(src_copy)], check=True)
    patch_cube_header(src_copy / CUBE_HDR, s2_l1=s2_l1, key_buf_num=key_buf_num)

    print(f'[build] building patched lightning_indexer (S2_BASIC_BLOCK={s2_l1}, KEY_BUF_NUM={key_buf_num})...', flush=True)
    subprocess.run(
        ['bash', 'build.sh', '--pkg', '--soc=ascend910b', '--ops=lightning_indexer',
         f'--vendor_name={VENDOR}', f'-j{jobs}'],
        cwd=src_copy,
        check=True,
    )
    pkgs = sorted((src_copy / 'build_out').glob(f'*{VENDOR}*.run'))
    if len(pkgs) != 1:
        raise RuntimeError(f'Expected 1 .run package in {src_copy / "build_out"}, found {pkgs}')
    install = cache_dir / 'opp'
    install.mkdir()
    env = os.environ.copy()
    env.pop('ASCEND_CUSTOM_OPP_PATH', None)
    subprocess.run(['bash', str(pkgs[0]), f'--install-path={install}'], check=True, env=env)
    loader = find_cached_loader(cache_dir)
    if loader is None:
        raise RuntimeError(f'Failed to locate set_env.bash under {install}')
    return loader


def run_worker_mode(args):
    import acl
    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    dtype = torch.bfloat16 if args.dtype == 'bf16' else torch.float16
    soc = acl.get_soc_name()

    configs = [
        ('V4_Pro_CSA_128K',  32768, 1024),
        ('V4_Pro_CSA_512K', 131072, 1024),
        ('V4_Pro_CSA_1M',   262144, 1024),
    ]

    def parse_pmu(csv_path: Path):
        with csv_path.open('r', encoding='utf-8', newline='') as f:
            for r in csv.DictReader(f):
                name = r.get('Name') or r.get('Op Name') or ''
                if 'LightningIndexer' in name or 'lightning_indexer' in name:
                    return {
                        'dur_us': r.get('Duration(us)', r.get('Task Duration(us)', '-')),
                        'aic_mac': r.get('aic_mac_ratio', '-'),
                        'aic_mte1': r.get('aic_mte1_ratio', '-'),
                        'aic_mte2': r.get('aic_mte2_ratio', '-'),
                        'fixp': r.get('aic_fixpipe_ratio', '-'),
                        'aiv_vec': r.get('aiv_vec_ratio', '-'),
                        'aiv_mte2': r.get('aiv_mte2_ratio', '-'),
                    }
        return None

    out_data = {'mode': args.worker_tag, 'device': soc, 'cases': {}, 'check_indices': None}

    for b in args.batches:
        for label, s_idx, topk in configs:
            torch.manual_seed(0)
            q = (torch.randn(b, 1, args.indexer_heads, args.indexer_dim, dtype=torch.float32) / math.sqrt(args.indexer_dim)).to(dtype).to(device)
            k = (torch.randn(b, s_idx, 1, args.indexer_dim, dtype=torch.float32) / math.sqrt(args.indexer_dim)).to(dtype).to(device)
            w = (torch.randn(b, 1, args.indexer_heads, dtype=torch.float32) / math.sqrt(args.indexer_heads)).to(dtype).to(device)

            def run_once():
                return torch_npu.npu_lightning_indexer(
                    q, k, w,
                    layout_query='BSND', layout_key='BSND',
                    sparse_count=topk, sparse_mode=0, return_value=False,
                )[0]

            with torch.inference_mode():
                out = run_once()
                torch.npu.synchronize()
                if out_data['check_indices'] is None:
                    # Save sorted indices of first 4 batches of first config for exact A/B accuracy check.
                    chk = out[:min(4, b)].cpu().reshape(-1, topk).tolist()
                    out_data['check_indices'] = [sorted(row) for row in chk]

                for _ in range(args.warmup):
                    run_once()
                torch.npu.synchronize()

                evs = []
                for _ in range(args.repeat):
                    s_ev = torch.npu.Event(enable_timing=True)
                    e_ev = torch.npu.Event(enable_timing=True)
                    s_ev.record()
                    run_once()
                    e_ev.record()
                    torch.npu.synchronize()
                    evs.append(s_ev.elapsed_time(e_ev) * 1000.0)

                pmu = None
                if args.profile and b == args.batches[0]:
                    prof_dir = Path('prof_li_l1') / f'{args.worker_tag}_{label}_b{b}_{datetime.now().strftime("%H%M%S")}'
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
                        pmu = parse_pmu(csvs[-1])

            del q, k, w, out
            torch.npu.empty_cache()

            key = f'{label}_b{b}'
            out_data['cases'][key] = {
                'label': label, 'batch': b, 's_idx': s_idx, 'topk': topk,
                'event_median_us': round(statistics.median(evs), 2),
                'pmu': pmu,
            }

    args.worker_out.write_text(json.dumps(out_data, indent=2), encoding='utf-8')


def run_with_loader(loader: Path | None, tag: str, out_json: Path, args):
    worker_cmd = [
        sys.executable, '-u', str(Path(__file__).resolve()),
        '--worker', '--worker-tag', tag, '--worker-out', str(out_json),
        '--dtype', args.dtype,
        '--indexer-heads', str(args.indexer_heads),
        '--indexer-dim', str(args.indexer_dim),
        '--warmup', str(args.warmup),
        '--repeat', str(args.repeat),
        '--batches', *(str(b) for b in args.batches),
    ]
    if args.profile:
        worker_cmd.append('--profile')

    if loader is None:
        env = os.environ.copy()
        env.pop('ASCEND_CUSTOM_OPP_PATH', None)
        subprocess.run(worker_cmd, check=True, env=env)
    else:
        cmd_str = f'source "{loader}" && ' + ' '.join(f'"{c}"' for c in worker_cmd)
        subprocess.run(['bash', '-lc', cmd_str], check=True)
    return json.loads(out_json.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--op-source', type=Path, default=Path('/tmp/sfa-cube-direct-yg2k2icb/ops-transformer'))
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/li-l1-512-cache'))
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--s2-l1', type=int, default=512, help='Patched S2_BASIC_BLOCK in L1 (stock=256)')
    parser.add_argument('--key-buf-num', type=int, default=2, help='Patched KEY_BUF_NUM in L1 (stock=3)')
    parser.add_argument('--jobs', type=int, default=16)
    parser.add_argument('--batches', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--indexer-heads', type=int, default=64)
    parser.add_argument('--indexer-dim', type=int, default=128)
    parser.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=30)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('li_l1_ab_results.json'))
    # Internal worker flags
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--worker-tag', type=str, default='stock', help=argparse.SUPPRESS)
    parser.add_argument('--worker-out', type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_worker_mode(args)
        return

    loader = None if args.rebuild else find_cached_loader(args.cache_dir)
    if loader is None:
        loader = build_patched_package(args.cache_dir, args.op_source, args.s2_l1, args.key_buf_num, args.jobs)
    else:
        print(f'[build] reusing cached vendor loader: {loader}', flush=True)

    with tempfile.TemporaryDirectory(prefix='li_l1_ab_') as tmp:
        stock_json = Path(tmp) / 'stock.json'
        patch_json = Path(tmp) / 'patched.json'
        print('\n[run] benchmarking STOCK CANN LightningIndexer...', flush=True)
        stock = run_with_loader(None, 'stock', stock_json, args)
        print('[run] benchmarking PATCHED L1-512 LightningIndexer...', flush=True)
        patched = run_with_loader(loader, 'patched', patch_json, args)

    # Accuracy check
    exact_match = (stock['check_indices'] == patched['check_indices'])
    overlaps = []
    for r1, r2 in zip(stock['check_indices'], patched['check_indices']):
        s1, s2 = set(r1), set(r2)
        overlaps.append(len(s1 & s2) / max(len(s1), 1))
    print(f'\n[check] exact_sorted_match={exact_match}  avg_topk_overlap={statistics.mean(overlaps)*100:.2f}%', flush=True)

    hdr = f"{'Case':<22} | {'Stock(us)':>10} | {'L1-512(us)':>10} | {'Speedup':>8} | {'Delta':>8}"
    print(f'\n=== Stock (S2_L1=256, 3buf, 32KB MTE2) vs Patched (S2_L1={args.s2_l1}, {args.key_buf_num}buf, {args.s2_l1*256//1024}KB MTE2) ===')
    print(hdr)
    print('-' * len(hdr))
    for k, s_row in stock['cases'].items():
        p_row = patched['cases'][k]
        s_us = s_row['event_median_us']
        p_us = p_row['event_median_us']
        sp = s_us / p_us
        delta_pct = (p_us - s_us) / s_us * 100.0
        print(f"{k:<22} | {s_us:>10.2f} | {p_us:>10.2f} | {sp:>7.3f}x | {delta_pct:>+7.2f}%")

    if args.profile:
        print(f'\n=== PipeUtilization PMU Comparison (B={args.batches[0]}) ===')
        ph = f"{'Case':<30} | {'Dur(us)':>9} | {'AIC_MAC':>7} | {'AIC_MT1':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7}"
        print(ph)
        print('-' * len(ph))
        for k, s_row in stock['cases'].items():
            if not s_row['pmu']:
                continue
            for tag, row in (('stock', s_row), ('L1-512', patched['cases'][k])):
                p = row['pmu']
                print(
                    f"{k + ' [' + tag + ']':<30} | {str(p['dur_us']):>9} | {str(p['aic_mac']):>7} | "
                    f"{str(p['aic_mte1']):>7} | {str(p['aic_mte2']):>7} | {str(p['fixp']):>6} | "
                    f"{str(p['aiv_vec']):>7} | {str(p['aiv_mte2']):>7}"
                )

    args.output.write_text(json.dumps({'stock': stock, 'patched': patched}, indent=2), encoding='utf-8')
    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

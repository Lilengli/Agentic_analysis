"""Compare CANN AIV gather and AIC direct KV load on the same sparse decode."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


SOURCE_URL = 'https://gitcode.com/cann/ops-transformer.git'
SFA_HOST = Path('attention/sparse_flash_attention/op_host')
VENDOR = 'sfa_cube_probe'
ROUTE_ENV = 'SFA_BENCH_KV_ROUTE'
ROUTE_MARKER = re.compile(r'^SFA_BENCH_ROUTE=(vector|cube) TILING_KEY=([0-9]+)$')
BENCHMARK = Path(__file__).with_name('benchmark_sparse_flash_attention.py')


def patch_tiling(path):
    source = path.read_text(encoding='utf-8')
    init = re.search(
        r'void\s+SFAMlaTiling::InitParams\(\)\s*\{.*?^\}', source, re.MULTILINE | re.DOTALL)
    key = re.search(
        r'void\s+SFAMlaTiling::GenTilingKey\(\)\s*\{.*?^\}', source, re.MULTILINE | re.DOTALL)
    if init is None or key is None:
        raise RuntimeError(f'Expected SFAMlaTiling functions in {path}')

    init_body = init.group()
    key_body = key.group()
    core_line = re.search(r'^[ \t]*coreNum_\s*=\s*aicNum_\s*;', init_body, re.MULTILINE)
    if (core_line is None or 'V_TEMPLATE_MODE' not in init_body or 'C_TEMPLATE_MODE' not in init_body
            or 'V_TEMPLATE_MODE' not in key_body or 'GET_TPL_TILING_KEY' not in key_body):
        raise RuntimeError(f'Unexpected SFA dispatch in {path}')

    override = '''
    const char *route = std::getenv("SFA_BENCH_KV_ROUTE");
    if (route != nullptr && sfaInfo_->s2Size != 0) {
        if (std::strcmp(route, "cube") == 0) {
            perfMode_ = SFAPerfMode::C_TEMPLATE_MODE;
        } else if (std::strcmp(route, "vector") == 0) {
            perfMode_ = SFAPerfMode::V_TEMPLATE_MODE;
        }
    }

'''
    # Verify the effective tiling key once, before the benchmark starts timing.
    marker = '''
    if (std::getenv("SFA_BENCH_KV_ROUTE") != nullptr) {
        static std::atomic_flag reported = ATOMIC_FLAG_INIT;
        if (!reported.test_and_set()) {
            const char *effectiveRoute = perfMode_ == SFAPerfMode::V_TEMPLATE_MODE ? "vector" : "cube";
            std::fprintf(stderr, "SFA_BENCH_ROUTE=%s TILING_KEY=%llu\\n", effectiveRoute,
                         static_cast<unsigned long long>(tilingKey_));
            std::fflush(stderr);
        }
    }
'''
    patched_init = init_body[:core_line.start()] + override + init_body[core_line.start():]
    patched_key = key_body[:-1] + marker + '}'
    source = source.replace(init_body, patched_init, 1).replace(key_body, patched_key, 1)
    include = source.find('#include ')
    if include < 0:
        raise RuntimeError(f'No include section in {path}')
    source = (source[:include] + '#include <atomic>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n'
              + source[include:])
    path.write_text(source, encoding='utf-8')


def find_cached_loader(cache_dir):
    install = cache_dir / 'opp'
    if not install.is_dir():
        return None, None
    loaders = sorted(install.glob(f'vendors/{VENDOR}*/bin/set_env.bash'))
    if len(loaders) != 1:
        return None, None
    rev_file = cache_dir / 'revision.txt'
    revision = rev_file.read_text(encoding='utf-8').strip() if rev_file.is_file() else 'cached'
    return loaders[0], revision


def build_package(build_dir, args):
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    source = build_dir / 'ops-transformer'
    source_url = str(args.op_source.resolve(strict=True)) if args.op_source else SOURCE_URL
    clone = ['git', 'clone', '--depth=1']
    if args.op_source:
        clone.append('--no-local')
    else:
        clone += ['--branch', args.cann_ref]
    subprocess.run([*clone, source_url, str(source)], check=True)
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    tilers = [path for path in (source / SFA_HOST).rglob('*.cpp')
              if 'SFAMlaTiling::InitParams' in path.read_text(encoding='utf-8')]
    if len(tilers) != 1:
        raise RuntimeError(f'Expected one SFAMlaTiling implementation under {source / SFA_HOST}, found {tilers}')
    patch_tiling(tilers[0])
    subprocess.run(
        ['bash', 'build.sh', '--pkg', '--soc=ascend910b', '--ops=sparse_flash_attention',
         f'--vendor_name={VENDOR}', f'-j{args.jobs}'],
        cwd=source, check=True,
    )
    packages = sorted((source / 'build_out').glob(f'*{VENDOR}*.run'))
    if len(packages) != 1:
        raise RuntimeError(f'Expected one {VENDOR} .run in {source / "build_out"}, found {packages}')
    install = build_dir / 'opp'
    install.mkdir()
    env = os.environ.copy()
    env.pop('ASCEND_CUSTOM_OPP_PATH', None)
    subprocess.run(['bash', str(packages[0]), f'--install-path={install}'], check=True, env=env)
    loaders = sorted(install.glob(f'vendors/{VENDOR}*/bin/set_env.bash'))
    if len(loaders) != 1:
        raise RuntimeError(f'Expected one vendor environment script under {install}, found {loaders}')
    (build_dir / 'revision.txt').write_text(revision + '\n', encoding='utf-8')
    return loaders[0], revision


def run_case(work, loader, route, sparse_block_size, args):
    report = work / f'bs{sparse_block_size}_{route}.json'
    log = work / f'bs{sparse_block_size}_{route}.log'
    env = os.environ.copy()
    env.pop('ASCEND_CUSTOM_OPP_PATH', None)
    env[ROUTE_ENV] = route
    command = [
        'bash', '-c', 'source "$1" && shift && exec "$@"', 'sfa-ab', str(loader),
        sys.executable, '-u', str(BENCHMARK), '--impl', 'cann',
        '--seq-kv', '16384', '--topk', '2048', '--sparse-block-size', str(sparse_block_size),
        '--dtype', 'bf16',
        '--seed', str(args.seed), '--warmup', str(args.warmup), '--repeat', str(args.repeat),
        '--output', str(report),
    ]
    markers = set()
    with log.open('w') as log_file, subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
            log_file.write(line)
            marker = ROUTE_MARKER.fullmatch(line.strip())
            if marker:
                markers.add((marker[1], int(marker[2])))
        if process.wait() != 0:
            raise RuntimeError(f'{route} benchmark failed. See {log}')
    if len(markers) != 1 or (route != 'default' and next(iter(markers))[0] != route):
        raise RuntimeError(f'Could not verify the {route} tiling route. Markers: {markers}. See {log}')
    (effective_route, key), = markers
    result = json.loads(report.read_text())
    if not result['results']['cann']['correct']:
        raise RuntimeError(f'{route} output failed reference validation. See {report}')
    result['effective_route'] = effective_route
    result['tiling_key'] = key
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--loader', type=Path, help='reuse an already built set_env.bash and skip clone/build')
    parser.add_argument('--cache-dir', type=Path, default=Path('/tmp/sfa_cube_probe_cache'),
                        help='persistent build cache directory (reused automatically across runs)')
    parser.add_argument('--rebuild', action='store_true', help='force re-clone and rebuild into --cache-dir')
    parser.add_argument('--op-source', type=Path, help='clone from a local, CANN-matched ops-transformer checkout')
    parser.add_argument('--cann-ref', default='9.1.0', help='official ops-transformer ref for the installed CANN')
    parser.add_argument('--sparse-block-size', type=int, nargs='+', default=[1],
                        help='one or more sparse_block_size values dividing 2048 (e.g. 1 8 16 32 64 128)')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--output', type=Path, default=Path('sfa_16k_cube_direct_ab.json'))
    args = parser.parse_args()
    if min(args.jobs, args.repeat) < 1 or args.warmup < 0:
        parser.error('jobs and repeat must be positive; warmup >= 0')
    for bs in args.sparse_block_size:
        if bs < 1 or 2048 % bs != 0:
            parser.error(f'sparse-block-size must be >= 1 and divide 2048, got {bs}')
    if not args.output.parent.is_dir():
        parser.error(f'output parent directory does not exist: {args.output.parent}')

    if args.loader:
        loader = args.loader.resolve(strict=True)
        revision = 'preinstalled'
        print(f'Reusing existing vendor loader: {loader}', flush=True)
    else:
        cached_loader, cached_rev = (None, None) if args.rebuild else find_cached_loader(args.cache_dir)
        if cached_loader is not None:
            loader, revision = cached_loader, cached_rev
            print(f'Reusing cached vendor loader from {args.cache_dir}: {loader}', flush=True)
        else:
            print(f'Building probe operator into cache directory: {args.cache_dir}', flush=True)
            loader, revision = build_package(args.cache_dir, args)

    work = Path(tempfile.mkdtemp(prefix='sfa-cube-run-'))
    print(f'SFA run logs directory: {work}', flush=True)

    runs = []
    summaries = []
    multi = len(args.sparse_block_size) > 1
    for bs in args.sparse_block_size:
        try:
            native = run_case(work, loader, 'default', bs, args)
            vector = run_case(work, loader, 'vector', bs, args)
            cube = run_case(work, loader, 'cube', bs, args)
            if vector['tiling_key'] == cube['tiling_key']:
                raise RuntimeError(f'Both runs selected tiling key {cube["tiling_key"]}. See {work}')
            vector_us = vector['results']['cann']['event_median_us']
            cube_us = cube['results']['cann']['event_median_us']
            speedup = vector_us / cube_us
            entry = {
                'sparse_block_size': bs,
                'native_default_route': native['effective_route'],
                'native_default_tiling_key': native['tiling_key'],
                'native_default': native,
                'vector_gather': vector,
                'cube_direct': cube,
                'vector_over_cube_event_speedup': speedup,
            }
            line = (
                f'sparse_block_size={bs} native={native["effective_route"]} '
                f'AIV gather {vector_us:.2f} us  AIC direct {cube_us:.2f} us  AIV/AIC={speedup:.3f}x'
            )
            print(line, flush=True)
            summaries.append(line)
            runs.append(entry)
        except RuntimeError as exc:
            if not multi:
                raise
            print(f'sparse_block_size={bs} FAILED: {exc}', flush=True)
            summaries.append(f'sparse_block_size={bs} FAILED: {exc}')
            runs.append({'sparse_block_size': bs, 'error': str(exc)})

    if not multi:
        result = {
            'ops_transformer_commit': revision,
            'vendor_environment': str(loader),
            'artifacts': str(work),
            **runs[0],
        }
    else:
        result = {
            'ops_transformer_commit': revision,
            'vendor_environment': str(loader),
            'artifacts': str(work),
            'runs': runs,
        }
        print('\n=== Summary ===', flush=True)
        for line in summaries:
            print(line, flush=True)

    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Saved {args.output}', flush=True)


if __name__ == '__main__':
    main()

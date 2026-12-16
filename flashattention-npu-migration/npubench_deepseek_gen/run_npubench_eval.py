"""Compile, validate numerical accuracy, and benchmark locally generated Ascend C kernels
using the official NPUKernelBench framework on an Ascend 910B host.

Run on the 910B host:
  python -u run_npubench_eval.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench \
    --ops RmsNorm SwiGlu BasicMatmul
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def find_task_dir(npubench_dir: Path, op_name: str) -> Path:
    matches = sorted((npubench_dir / 'tasks').glob(f'level*/*/{op_name}'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected 1 task dir for {op_name} under {npubench_dir / "tasks"}, found {matches}')
    return matches[0]


def tail_file(path: str, max_lines: int = 80) -> str:
    p = Path(path)
    if not p.is_file():
        return f'(log file not found: {path})'
    lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    return '\n'.join(lines[-max_lines:])


def run_eval_worker(args):
    """Run NPUKernelBench precision + optional performance eval in a fresh process
    where ASCEND_CUSTOM_OPP_PATH and LD_LIBRARY_PATH are already set before torch_npu loads."""
    npubench_dir = args.npubench_dir.resolve()
    sys.path.insert(0, str(npubench_dir))
    os.chdir(npubench_dir)

    sys.argv = [
        sys.argv[0],
        '-config', args.cfg_name,
        '-test_mode', 'dynamic',
        '-template_mode', 'kernel_only',
    ]

    from framework.task_object import TaskObject
    from framework.batch_precision_eval import run_precision_single
    from framework.batch_performance_eval import run_performance_single

    task_obj = TaskObject(args.shadow_task, sample_id=0)
    pr = run_precision_single(task_obj, idx=0)
    out = {
        'op_name': task_obj.op_name,
        'precision_success': bool(pr and pr.success),
        'n_success': int(pr.n_success) if pr else 0,
        'n_failed': int(pr.n_failed) if pr else 0,
        'precision_log': pr.log_file if pr else task_obj.eval_precision_log_path,
        'precision_rows': pr.results_dict if (pr and pr.results_dict) else [],
        'perf_success': False,
        'perf_rows': {},
    }

    if out['precision_success'] and not args.skip_perf:
        perf = run_performance_single(task_obj, idx=0)
        out['perf_success'] = bool(perf and perf.success)
        if perf and perf.results_dict:
            if isinstance(perf.results_dict, dict):
                out['perf_rows'] = {str(k): list(v) if isinstance(v, tuple) else v for k, v in perf.results_dict.items()}
            else:
                out['perf_rows'] = perf.results_dict
        out['perf_log'] = perf.log_file if perf else task_obj.eval_perf_log_path

    Path(args.worker_out).write_text(json.dumps(out, indent=2, default=str), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--npubench-dir', type=Path,
        default=Path('/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench'),
    )
    parser.add_argument('--ops', type=str, nargs='+', default=['RmsNorm', 'SwiGlu', 'BasicMatmul'])
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/npubench_deepseek_eval'))
    parser.add_argument('--skip-compile', action='store_true',
                        help='Reuse already compiled ops under --work-dir without recompiling')
    parser.add_argument('--skip-perf', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    # Internal worker flags
    parser.add_argument('--eval-worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--shadow-task', type=str, default='', help=argparse.SUPPRESS)
    parser.add_argument('--cfg-name', type=str, default='.deepseek_eval_config.yaml', help=argparse.SUPPRESS)
    parser.add_argument('--worker-out', type=str, default='', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.eval_worker:
        run_eval_worker(args)
        return

    npubench_dir = args.npubench_dir.resolve()
    if not (npubench_dir / 'framework').is_dir():
        raise RuntimeError(
            f'NPUKernelBench not found at {npubench_dir}. Clone it first:\n'
            f'  git clone --depth=1 https://github.com/weich97/NPUKernelBench.git {npubench_dir}'
        )

    candidates_root = Path(__file__).resolve().parent / 'candidates'

    if 'ASCEND_HOME_PATH' not in os.environ:
        for cand in ('/usr/local/Ascend/ascend-toolkit/latest', '/usr/local/Ascend/cann'):
            if Path(cand).is_dir():
                os.environ['ASCEND_HOME_PATH'] = cand
                break

    if not args.skip_compile:
        if args.work_dir.exists():
            shutil.rmtree(args.work_dir)
        args.work_dir.mkdir(parents=True)
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)

    cfg_name = '.deepseek_eval_config.yaml'
    cfg_yaml = npubench_dir / cfg_name
    cfg_yaml.write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\n'
        f'log_dir: "log"\n'
        f'build_dir: "build"\n'
        f'encoding: "utf-8"\n'
        f'n_sample: 1\n'
        f'n_case: 1\n'
        f'show_result_log_file: False\n'
        f'static_shape_mode: False\n'
        f'kernel_only_mode: True\n'
        f'chat:\n'
        f'  active: False\n'
        f'  api_model: "vllm"\n'
        f'  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n'
        f'  model_path: ""\n'
        f'  num_processes: 1\n'
        f'  timeout: 600\n'
        f'  temperature: 0.0\n'
        f'  max_tokens: 16384\n'
        f'compile:\n'
        f'  mode: "msopgen"\n'
        f'  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n'
        f'  num_processes: 4\n'
        f'eval:\n'
        f'  verbose: False\n'
        f'  gpu_devices: [{args.device}]\n'
        f'  num_perf_trials: 100\n'
        f'  num_correct_trials: 1\n'
        f'  max_rel_error: 0.001\n'
        f'  max_abs_error: 0.001\n'
        f'  timeout_perf: 120\n'
        f'  timeout_precision: 300\n',
        encoding='utf-8',
    )

    sys.path.insert(0, str(npubench_dir))
    old_cwd = os.getcwd()
    os.chdir(npubench_dir)

    sys.argv = [
        sys.argv[0],
        '-config', cfg_name,
        '-test_mode', 'dynamic',
        '-template_mode', 'kernel_only',
    ]

    from framework.task_object import TaskObject
    from framework.batch_compile import batch_compile

    task_objs = []
    for op in args.ops:
        cand_dir = candidates_root / op
        if not cand_dir.is_dir():
            raise RuntimeError(f'Missing candidate directory: {cand_dir}')
        orig_task = find_task_dir(npubench_dir, op)
        rel_task = orig_task.relative_to(npubench_dir / 'tasks')
        shadow_task = args.work_dir / 'tasks' / rel_task
        if not args.skip_compile:
            shadow_task.mkdir(parents=True, exist_ok=True)
            shutil.copytree(orig_task / 'validation', shadow_task / 'validation', dirs_exist_ok=True)
            if (orig_task / 'api_desc.md').is_file():
                shutil.copy2(orig_task / 'api_desc.md', shadow_task / 'api_desc.md')
            shutil.copytree(cand_dir / 'op_host', shadow_task / 'question' / 'op_host', dirs_exist_ok=True)
            shutil.copytree(cand_dir / 'op_kernel', shadow_task / 'question' / 'op_kernel', dirs_exist_ok=True)

        task_objs.append((str(shadow_task.resolve()), TaskObject(str(shadow_task.resolve()), sample_id=0)))

    if not args.skip_compile:
        print(f'\n[1/3] Compiling {len(task_objs)} candidate Ascend C kernels via NPUKernelBench...', flush=True)
        batch_compile([t for _, t in task_objs], num_processes=min(len(task_objs), 4), timeout=300, verbose=True)

    compiled = []
    for shadow_task, t in task_objs:
        ok = bool(t.check_compile_success()[0])
        print(f'  COMPILE {t.op_name:<16}: {"PASS" if ok else "FAIL"}', flush=True)
        if ok:
            compiled.append((shadow_task, t))
        else:
            print(f'--- Compile log tail ({t.compile_log_path}) ---', flush=True)
            print(tail_file(t.compile_log_path, 60), flush=True)
            print('---------------------------------------------', flush=True)

    eval_results = {}
    if compiled:
        print(f'\n[2/3] Running isolated precision & perf evaluation on {len(compiled)} compiled ops...', flush=True)
        for shadow_task, t in compiled:
            lib_path = t.find_custom_lib_path(t.src_path)
            worker_out = args.work_dir / f'eval_{t.op_name}.json'
            env = os.environ.copy()
            if lib_path:
                env['ASCEND_CUSTOM_OPP_PATH'] = f'{lib_path}:' + env.get('ASCEND_CUSTOM_OPP_PATH', '')
                opapi_lib = str(Path(lib_path) / 'op_api' / 'lib')
                env['LD_LIBRARY_PATH'] = f'{opapi_lib}:' + env.get('LD_LIBRARY_PATH', '')
            env['PYTHONPATH'] = f'{Path(t.build_path).resolve()}:{npubench_dir}:' + env.get('PYTHONPATH', '')

            cmd = [
                sys.executable, '-u', str(Path(__file__).resolve()),
                '--eval-worker',
                '--npubench-dir', str(npubench_dir),
                '--shadow-task', shadow_task,
                '--cfg-name', cfg_name,
                '--worker-out', str(worker_out),
            ]
            if args.skip_perf:
                cmd.append('--skip-perf')

            try:
                proc = subprocess.run(cmd, env=env, text=True, timeout=180)
            except subprocess.TimeoutExpired:
                print(f'  EVAL {t.op_name:<16}: TIMEOUT (>180s)', flush=True)
                continue
            if proc.returncode != 0 or not worker_out.is_file():
                print(f'  EVAL {t.op_name:<16}: WORKER CRASHED (rc={proc.returncode})', flush=True)
                continue

            res = json.loads(worker_out.read_text(encoding='utf-8'))
            eval_results[t.op_name] = res
            p_ok = res['precision_success']
            print(
                f'  PRECISION {t.op_name:<14}: {"PASS" if p_ok else "FAIL"} '
                f'(pass={res["n_success"]}, fail={res["n_failed"]})',
                flush=True,
            )
            if not p_ok:
                print(f'--- Precision log tail ({res["precision_log"]}) ---', flush=True)
                print(tail_file(res['precision_log'], 45), flush=True)
                print('-----------------------------------------------', flush=True)
            elif res.get('perf_rows'):
                print(f'  PERF {t.op_name:<19}: {res["perf_rows"]}', flush=True)

    os.chdir(old_cwd)
    print('\n=== Phase-1 Summary ===', flush=True)
    for _, t in task_objs:
        c_ok = bool(t.check_compile_success()[0])
        p_ok = bool(eval_results.get(t.op_name, {}).get('precision_success', False))
        r = eval_results.get(t.op_name, {})
        extra = f'({r.get("n_success", 0)}/{r.get("n_success", 0) + r.get("n_failed", 0)})' if r else ''
        print(f'  {t.op_name:<16} | compile={"PASS" if c_ok else "FAIL":<4} | precision={"PASS" if p_ok else "FAIL":<4} {extra}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

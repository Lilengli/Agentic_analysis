"""Compile, validate numerical accuracy, and benchmark locally generated Ascend C kernels
using the official NPUKernelBench framework on an Ascend 910B host.

Run on the 910B host:
  python -u run_npubench_eval.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench \
    --ops RmsNorm SwiGlu BasicMatmul
"""

import argparse
import os
import shutil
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--npubench-dir', type=Path,
        default=Path('/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench'),
    )
    parser.add_argument('--ops', type=str, nargs='+', default=['RmsNorm', 'SwiGlu', 'BasicMatmul'])
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/npubench_deepseek_eval'))
    parser.add_argument('--skip-perf', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()

    npubench_dir = args.npubench_dir.resolve()
    if not (npubench_dir / 'framework').is_dir():
        raise RuntimeError(
            f'NPUKernelBench not found at {npubench_dir}. Clone it first:\n'
            f'  git clone --depth=1 https://github.com/weich97/NPUKernelBench.git {npubench_dir}'
        )

    candidates_root = Path(__file__).resolve().parent / 'candidates'

    # Ensure ASCEND_HOME_PATH is set for NPUKernelBench's build.sh
    if 'ASCEND_HOME_PATH' not in os.environ:
        for cand in ('/usr/local/Ascend/ascend-toolkit/latest', '/usr/local/Ascend/cann'):
            if Path(cand).is_dir():
                os.environ['ASCEND_HOME_PATH'] = cand
                break

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True)

    # Write a dedicated YAML config inside npubench_dir (kernel_gen_config.py joins relative to repo root).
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
        f'  verbose: True\n'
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

    # Pass -config + -test_mode dynamic so both parent and multiprocessing workers load identical config.
    sys.argv = [
        sys.argv[0],
        '-config', cfg_name,
        '-test_mode', 'dynamic',
        '-template_mode', 'kernel_only',
    ]

    from framework.kernel_gen_config import config
    from framework.task_object import TaskObject
    from framework.batch_compile import batch_compile
    from framework.batch_precision_eval import batch_precision_test
    from framework.batch_performance_eval import batch_performance_test

    task_objs = []
    for op in args.ops:
        cand_dir = candidates_root / op
        if not cand_dir.is_dir():
            raise RuntimeError(f'Missing candidate directory: {cand_dir}')
        orig_task = find_task_dir(npubench_dir, op)
        rel_task = orig_task.relative_to(npubench_dir / 'tasks')
        shadow_task = args.work_dir / 'tasks' / rel_task
        shadow_task.mkdir(parents=True, exist_ok=True)

        # Copy validation/ and api_desc.md from NPUKernelBench, and inject our candidate op_host + op_kernel
        shutil.copytree(orig_task / 'validation', shadow_task / 'validation', dirs_exist_ok=True)
        if (orig_task / 'api_desc.md').is_file():
            shutil.copy2(orig_task / 'api_desc.md', shadow_task / 'api_desc.md')
        shutil.copytree(cand_dir / 'op_host', shadow_task / 'question' / 'op_host', dirs_exist_ok=True)
        shutil.copytree(cand_dir / 'op_kernel', shadow_task / 'question' / 'op_kernel', dirs_exist_ok=True)

        task_objs.append(TaskObject(str(shadow_task.resolve()), sample_id=0))

    print(f'\n[1/3] Compiling {len(task_objs)} candidate Ascend C kernels via NPUKernelBench...', flush=True)
    batch_compile(task_objs, num_processes=min(len(task_objs), 4), timeout=300, verbose=True)

    compiled = []
    for t in task_objs:
        ok = bool(t.compile_result and t.compile_result.success)
        print(f'  COMPILE {t.op_name:<16}: {"PASS" if ok else "FAIL"}', flush=True)
        if ok:
            compiled.append(t)
        else:
            print(f'--- Compile log tail ({t.compile_log_path}) ---', flush=True)
            print(tail_file(t.compile_log_path, 60), flush=True)
            print('---------------------------------------------', flush=True)

    passed_prec = []
    if compiled:
        print(f'\n[2/3] Running NPUKernelBench numerical precision checks on {len(compiled)} compiled ops...', flush=True)
        batch_precision_test(compiled, num_processes=1, timeout=300)
        for t in compiled:
            pr = t.precision_result
            ok = bool(pr and pr.success)
            n_ok = pr.n_success if pr else 0
            n_fail = pr.n_failed if pr else 0
            print(f'  PRECISION {t.op_name:<14}: {"PASS" if ok else "FAIL"} (pass={n_ok}, fail={n_fail})', flush=True)
            if ok:
                passed_prec.append(t)
            else:
                print(f'--- Precision log tail ({t.eval_precision_log_path}) ---', flush=True)
                print(tail_file(t.eval_precision_log_path, 60), flush=True)
                print('-----------------------------------------------', flush=True)

    if passed_prec and not args.skip_perf:
        print(f'\n[3/3] Running NPUKernelBench performance evaluation on {len(passed_prec)} verified ops...', flush=True)
        batch_performance_test(passed_prec, num_processes=1, timeout=180)
        for t in passed_prec:
            print(f'\n=== Performance: {t.op_name} ===', flush=True)
            print(t.perf_result, flush=True)

    os.chdir(old_cwd)
    print('\n=== Phase-1 Summary ===', flush=True)
    for t in task_objs:
        c_ok = bool(t.compile_result and t.compile_result.success)
        p_ok = bool(t.precision_result and t.precision_result.success)
        print(f'  {t.op_name:<16} | compile={"PASS" if c_ok else "FAIL":<4} | precision={"PASS" if p_ok else "FAIL":<4}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

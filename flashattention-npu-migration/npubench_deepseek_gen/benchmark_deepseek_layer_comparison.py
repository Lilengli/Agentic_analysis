"""Head-to-head DeepSeek-V3 Layer Comparison:
NPUKernelBench-Generated Ascend C Kernels vs Official Huawei Expert Kernels (torch_npu / CANN)
on Ascend 910B2C (FP16, B=16, seq_kv=2048, E=64 local experts, topk=8).

Compiles (or reuses cached) all 5 NPUKernelBench-generated Ascend C ops:
  1. RmsNorm
  2. SwiGlu
  3. BasicMatmul
  4. Mla (Paged DeepSeek MLA)
  5. GroupedMatmulSliceM (MoE GroupedMatmul)

For every operator instance in a DeepSeek-V3 MoE layer, runs each generated kernel in a clean
isolated subprocess (preventing kernel_gen_ops / libcust_opapi.so symbol collisions), verifies
numerical accuracy against the official expert op on the exact DeepSeek shape, measures NPU
Event median latency + PipeUtilization PMU for BOTH, and rolls up the full-layer comparison!

Run on the 910B host:
  python -u npubench_deepseek_gen/benchmark_deepseek_layer_comparison.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench \
    --batch 16 --seq-kv 2048 --profile
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ALL_OPS = ['RmsNorm', 'SwiGlu', 'BasicMatmul', 'Mla', 'GroupedMatmulSliceM']


def find_task_dir(npubench_dir: Path, op_name: str) -> Path:
    matches = sorted((npubench_dir / 'tasks').glob(f'level*/*/{op_name}'))
    if len(matches) != 1:
        raise RuntimeError(f'Expected 1 task dir for {op_name}, found {matches}')
    return matches[0]


def parse_pmu_csv(csv_path: Path):
    rows = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            try:
                dur = float(r.get('Duration(us)') or r.get('Task Duration(us)') or 0.0)
            except ValueError:
                dur = 0.0
            if dur > 0:
                rows.append((dur, r))
    if not rows:
        return None
    # Pick dominant kernel in the profiled invocation
    rows.sort(key=lambda x: -x[0])
    dur, r = rows[0]
    return {
        'kernel': r.get('Name') or r.get('Op Name') or '-',
        'dur_us': round(dur, 2),
        'aic_mac': r.get('aic_mac_ratio', r.get('mac_ratio', '-')),
        'aic_mte2': r.get('aic_mte2_ratio', r.get('mte2_ratio', '-')),
        'fixp': r.get('aic_fixpipe_ratio', r.get('fixpipe_ratio', '-')),
        'aiv_vec': r.get('aiv_vec_ratio', r.get('vec_ratio', '-')),
        'aiv_mte2': r.get('aiv_mte2_ratio', '-'),
        'aiv_mte3': r.get('aiv_mte3_ratio', r.get('mte3_ratio', '-')),
    }


def bench_and_profile(torch, torch_npu, fn, warmup, repeat, do_profile, prof_tag):
    with torch.inference_mode():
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
            prof_dir = Path('/tmp/prof_ds_layer_cmp') / f'{prof_tag}_{datetime.now().strftime("%H%M%S")}'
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
                pmu = parse_pmu_csv(csvs[-1])

    return round(statistics.median(evs), 2), pmu


def run_op_worker(args):
    import torch
    import torch_npu
    import kernel_gen_ops

    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    dtype = torch.float16
    b = args.batch
    s_kv = args.seq_kv
    num_experts = args.num_experts
    topk_exp = args.topk_experts
    h = 7168
    q_rank = 1536
    kv_rank = 512
    rope_dim = 64
    num_heads = 128
    inter = 2048

    records = []

    def eval_instance(stage_name, mult, expert_fn, gen_fn):
        with torch.inference_mode():
            ref_out = expert_fn()
            gen_out = gen_fn()
            torch.npu.synchronize()
            if isinstance(ref_out, (tuple, list)):
                ref_out = ref_out[0]
            if isinstance(gen_out, (tuple, list)):
                gen_out = gen_out[0]
            ref_f = ref_out.reshape(-1).float().cpu()
            gen_f = gen_out.reshape(-1).float().cpu()
            finite = bool(torch.isfinite(gen_f).all())
            max_abs = float((ref_f - gen_f).abs().max().item()) if finite else float('nan')
            max_ref = float(ref_f.abs().max().item()) + 1e-6
            rel_err = max_abs / max_ref if finite else float('nan')
            if (not finite) or rel_err > 2e-3:
                print(f'  [debug {stage_name}] ref_shape={tuple(ref_out.shape)} gen_shape={tuple(gen_out.shape)} max_abs={max_abs:.6f} rel={rel_err:.6f}', flush=True)
                if ref_out.dim() == 3:
                    for hh in range(min(4, ref_out.shape[1])):
                        hd = (ref_out[0, hh].float() - gen_out[0, hh].float()).abs().max().item()
                        print(f'    b0 h{hh}: max_diff={hd:.6f} ref[:3]={ref_out[0,hh,:3].float().cpu().tolist()} gen[:3]={gen_out[0,hh,:3].float().cpu().tolist()}', flush=True)

        exp_us, exp_pmu = bench_and_profile(
            torch, torch_npu, expert_fn, args.warmup, args.repeat, args.profile, f'exp_{stage_name}'
        )
        gen_us, gen_pmu = bench_and_profile(
            torch, torch_npu, gen_fn, args.warmup, args.repeat, args.profile, f'gen_{stage_name}'
        )
        records.append({
            'op': args.worker_op,
            'stage': stage_name,
            'mult': mult,
            'finite': finite,
            'max_abs_err': round(max_abs, 5) if finite else None,
            'rel_err': round(rel_err, 5) if finite else None,
            'expert_us': exp_us,
            'gen_us': gen_us,
            'slowdown': round(gen_us / max(exp_us, 1e-6), 2),
            'expert_layer_us': round(exp_us * mult, 2),
            'gen_layer_us': round(gen_us * mult, 2),
            'expert_pmu': exp_pmu,
            'gen_pmu': gen_pmu,
        })

    torch.manual_seed(0)

    if args.worker_op == 'RmsNorm':
        for stage, dim, mult in (('rmsnorm_hidden', h, 2), ('rmsnorm_q_lora', q_rank, 1)):
            x = torch.randn(b, dim, dtype=dtype, device=device)
            g = torch.ones(dim, dtype=dtype, device=device)
            eval_instance(
                stage, mult,
                lambda x=x, g=g: torch_npu.npu_rms_norm(x, g, epsilon=1e-6)[0],
                lambda x=x, g=g: kernel_gen_ops.rms_norm(x, g, 1e-6)[0],
            )

    elif args.worker_op == 'SwiGlu':
        for stage, rows, mult in (('swiglu_moe', b * topk_exp, 1), ('swiglu_shared', b, 1)):
            x = torch.randn(rows, inter * 2, dtype=dtype, device=device)
            eval_instance(
                stage, mult,
                lambda x=x: torch_npu.npu_swiglu(x, dim=-1),
                lambda x=x: kernel_gen_ops.swi_glu(x, -1),
            )

    elif args.worker_op == 'BasicMatmul':
        linear_specs = [
            ('proj_q_a', b, h, q_rank, 1),
            ('proj_q_b_rope', b, q_rank, num_heads * rope_dim, 1),
            ('proj_kv_a', b, h, kv_rank + rope_dim, 1),
            ('proj_o', b, num_heads * 128, h, 1),
            ('proj_router', b, h, num_experts, 1),
            ('proj_shared_w13', b, h, inter * 2, 1),
            ('proj_shared_w2', b, inter, h, 1),
        ]
        for stage, m, k, n, mult in linear_specs:
            a = (torch.randn(m, k, dtype=torch.float32, device=device) / math.sqrt(k)).to(dtype)
            w = (torch.randn(k, n, dtype=torch.float32, device=device) / math.sqrt(k)).to(dtype)
            eval_instance(
                stage, mult,
                lambda a=a, w=w: torch.matmul(a, w),
                lambda a=a, w=w: kernel_gen_ops.basic_matmul(a, w),
            )

    elif args.worker_op == 'Mla':
        block_size = 128
        num_blocks_per_seq = (s_kv + block_size - 1) // block_size
        total_blocks = b * num_blocks_per_seq
        q_nope = (torch.randn(b, num_heads, kv_rank, dtype=torch.float32, device=device) / math.sqrt(kv_rank)).to(dtype)
        q_rope = (torch.randn(b, num_heads, rope_dim, dtype=torch.float32, device=device) / math.sqrt(rope_dim)).to(dtype)
        kv_nope = (torch.randn(total_blocks, block_size, 1, kv_rank, dtype=torch.float32, device=device) / math.sqrt(kv_rank)).to(dtype)
        kv_rope = (torch.randn(total_blocks, block_size, 1, rope_dim, dtype=torch.float32, device=device) / math.sqrt(rope_dim)).to(dtype)
        block_tables = torch.arange(total_blocks, dtype=torch.int32, device=device).reshape(b, num_blocks_per_seq)
        q_lens = [1] * b
        k_lens = [s_kv] * b

        # Expert baseline: official npu_sparse_flash_attention on the exact same kv_len=s_kv tokens
        kv_nope_flat = kv_nope.reshape(b, num_blocks_per_seq * block_size, 1, kv_rank)[:, :s_kv].contiguous()
        kv_rope_flat = kv_rope.reshape(b, num_blocks_per_seq * block_size, 1, rope_dim)[:, :s_kv].contiguous()
        sparse_idx = torch.arange(s_kv, dtype=torch.int32, device=device).reshape(1, 1, 1, s_kv).expand(b, 1, 1, s_kv).contiguous()
        scale = 1.0 / math.sqrt(kv_rank + rope_dim)
        q_nope_4d = q_nope.unsqueeze(1).contiguous()
        q_rope_4d = q_rope.unsqueeze(1).contiguous()

        eval_instance(
            f'mla_decode_kv{s_kv}', 1,
            lambda: torch_npu.npu_sparse_flash_attention(
                q_nope_4d, kv_nope_flat, kv_nope_flat, sparse_idx,
                scale_value=scale, sparse_block_size=1,
                query_rope=q_rope_4d, key_rope=kv_rope_flat,
                layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
            )[0].squeeze(1),
            lambda: kernel_gen_ops.mla(q_nope, q_rope, kv_nope, kv_rope, block_tables, q_lens, k_lens),
        )

    elif args.worker_op == 'GroupedMatmulSliceM':
        total_tok = b * topk_exp
        # Balanced token distribution across local experts (cumsum for SliceM, counts for expert npu_grouped_matmul)
        base_cnt = total_tok // num_experts
        rem = total_tok % num_experts
        counts = [base_cnt + (1 if i < rem else 0) for i in range(num_experts)]
        cumsum = []
        acc = 0
        for c_val in counts:
            acc += c_val
            cumsum.append(acc)
        group_list_cumsum = torch.tensor(cumsum, dtype=torch.int64, device=device)
        group_list_counts = torch.tensor(counts, dtype=torch.int64, device=device)

        for stage, k, n in (('moe_gmm_w13', h, inter * 2), ('moe_gmm_w2', inter, h)):
            a = (torch.randn(total_tok, k, dtype=torch.float32, device=device) / math.sqrt(k)).to(dtype)
            w = (torch.randn(num_experts, k, n, dtype=torch.float32, device=device) / math.sqrt(k)).to(dtype)
            eval_instance(
                stage, 1,
                lambda a=a, w=w: torch_npu.npu_grouped_matmul(
                    x=[a], weight=[w], bias=None, group_list=group_list_counts,
                    split_item=2, group_type=0, group_list_type=1,
                )[0],
                lambda a=a, w=w: kernel_gen_ops.grouped_matmul_slice_m(a, w, group_list_cumsum),
            )

    Path(args.worker_out).write_text(json.dumps(records, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--npubench-dir', type=Path,
        default=Path('/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench'),
    )
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/npubench_deepseek_all5'))
    parser.add_argument('--ops', type=str, nargs='+', default=ALL_OPS)
    parser.add_argument('--skip-compile', action='store_true')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--seq-kv', type=int, default=2048,
                        help='Attended KV tokens per request (2048 matches DeepSeek-V3.2 TopK=2048)')
    parser.add_argument('--num-experts', type=int, default=64)
    parser.add_argument('--topk-experts', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('deepseek_layer_npubench_vs_expert.json'))
    # Internal worker flags
    parser.add_argument('--worker-op', type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--worker-out', type=str, default='', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_op:
        run_op_worker(args)
        return

    npubench_dir = args.npubench_dir.resolve()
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

    cfg_name = '.deepseek_all5_config.yaml'
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 5\n'
        f'eval:\n  verbose: False\n  gpu_devices: [{args.device}]\n'
        f'  num_perf_trials: 100\n  num_correct_trials: 1\n'
        f'  max_rel_error: 0.001\n  max_abs_error: 0.001\n'
        f'  timeout_perf: 120\n  timeout_precision: 300\n',
        encoding='utf-8',
    )

    sys.path.insert(0, str(npubench_dir))
    old_cwd = os.getcwd()
    os.chdir(npubench_dir)
    sys.argv = [sys.argv[0], '-config', cfg_name, '-test_mode', 'dynamic', '-template_mode', 'kernel_only']

    from framework.task_object import TaskObject
    from framework.batch_compile import batch_compile

    task_objs = []
    for op in args.ops:
        orig_task = find_task_dir(npubench_dir, op)
        rel_task = orig_task.relative_to(npubench_dir / 'tasks')
        shadow_task = args.work_dir / 'tasks' / rel_task
        if not args.skip_compile:
            shadow_task.mkdir(parents=True, exist_ok=True)
            shutil.copytree(orig_task / 'validation', shadow_task / 'validation', dirs_exist_ok=True)
            if (orig_task / 'api_desc.md').is_file():
                shutil.copy2(orig_task / 'api_desc.md', shadow_task / 'api_desc.md')
            shutil.copytree(candidates_root / op / 'op_host', shadow_task / 'question' / 'op_host', dirs_exist_ok=True)
            shutil.copytree(candidates_root / op / 'op_kernel', shadow_task / 'question' / 'op_kernel', dirs_exist_ok=True)
        task_objs.append(TaskObject(str(shadow_task.resolve()), sample_id=0))

    if not args.skip_compile:
        print(f'[1/2] Compiling all {len(task_objs)} generated Ascend C kernels...', flush=True)
        batch_compile(task_objs, num_processes=5, timeout=300, verbose=True)

    all_records = []
    print(f'\n[2/2] Benchmarking DeepSeek-V3 Layer Shapes (B={args.batch}, seq_kv={args.seq_kv}, E={args.num_experts}, FP16)...', flush=True)
    for t in task_objs:
        if not t.check_compile_success()[0]:
            print(f'  SKIP {t.op_name}: compile failed', flush=True)
            continue
        lib_path = t.find_custom_lib_path(t.src_path)
        worker_out = args.work_dir / f'bench_{t.op_name}.json'
        env = os.environ.copy()
        if lib_path:
            env['ASCEND_CUSTOM_OPP_PATH'] = f'{lib_path}:' + env.get('ASCEND_CUSTOM_OPP_PATH', '')
            env['LD_LIBRARY_PATH'] = f'{Path(lib_path) / "op_api" / "lib"}:' + env.get('LD_LIBRARY_PATH', '')
        env['PYTHONPATH'] = f'{Path(t.build_path).resolve()}:' + env.get('PYTHONPATH', '')

        cmd = [
            sys.executable, '-u', str(Path(__file__).resolve()),
            '--worker-op', t.op_name,
            '--worker-out', str(worker_out),
            '--batch', str(args.batch),
            '--seq-kv', str(args.seq_kv),
            '--num-experts', str(args.num_experts),
            '--topk-experts', str(args.topk_experts),
            '--warmup', str(args.warmup),
            '--repeat', str(args.repeat),
            '--device', str(args.device),
        ]
        if args.profile:
            cmd.append('--profile')

        proc = subprocess.run(cmd, env=env, text=True, timeout=300)
        if proc.returncode != 0 or not worker_out.is_file():
            print(f'  FAIL {t.op_name}: worker rc={proc.returncode}', flush=True)
            continue
        all_records.extend(json.loads(worker_out.read_text(encoding='utf-8')))

    os.chdir(old_cwd)

    print(f'\n=== DeepSeek-V3 Layer Comparison: NPUKernelBench-Generated Ascend C vs Official Expert (B={args.batch}, KV={args.seq_kv}, FP16) ===')
    hdr = f"{'Stage':<20} | {'Op':<19} | {'x':>2} | {'RelErr':>8} | {'Expert(us)':>10} | {'Gen(us)':>10} | {'Gap(Gen/Exp)':>12}"
    print(hdr)
    print('-' * len(hdr))
    tot_exp = 0.0
    tot_gen = 0.0
    for r in all_records:
        tot_exp += r['expert_layer_us']
        tot_gen += r['gen_layer_us']
        rel_s = f"{r['rel_err']:.2e}" if r['rel_err'] is not None else 'NaN'
        print(
            f"{r['stage']:<20} | {r['op']:<19} | {r['mult']:>2d} | {rel_s:>8} | "
            f"{r['expert_layer_us']:>10.2f} | {r['gen_layer_us']:>10.2f} | {r['slowdown']:>11.2f}x"
        )
    print('-' * len(hdr))
    print(
        f"{'FULL LAYER TOTAL':<20} | {'(5 core op families)':<19} |    | {'':>8} | "
        f"{tot_exp:>10.2f} | {tot_gen:>10.2f} | {tot_gen / max(tot_exp, 1e-6):>11.2f}x"
    )

    if args.profile:
        print('\n=== PipeUtilization PMU Breakdown (Expert vs Generated) ===')
        ph = f"{'Stage [Impl]':<28} | {'Dur(us)':>9} | {'AIC_MAC':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7} | {'AIV_MT3':>7}"
        print(ph)
        print('-' * len(ph))
        for r in all_records:
            for tag, p in (('Expert', r['expert_pmu']), ('Gen', r['gen_pmu'])):
                if not p:
                    continue
                print(
                    f"{r['stage'][:20] + ' [' + tag + ']':<28} | {str(p['dur_us']):>9} | {str(p['aic_mac']):>7} | "
                    f"{str(p['aic_mte2']):>7} | {str(p['fixp']):>6} | {str(p['aiv_vec']):>7} | "
                    f"{str(p['aiv_mte2']):>7} | {str(p['aiv_mte3']):>7}"
                )

    args.output.write_text(json.dumps({
        'batch': args.batch, 'seq_kv': args.seq_kv, 'num_experts': args.num_experts,
        'total_expert_us': round(tot_exp, 2), 'total_gen_us': round(tot_gen, 2),
        'layer_gap_x': round(tot_gen / max(tot_exp, 1e-6), 2),
        'records': all_records,
    }, indent=2), encoding='utf-8')
    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

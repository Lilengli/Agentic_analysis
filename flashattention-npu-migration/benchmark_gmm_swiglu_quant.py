"""A/B benchmark: unfused (GroupedMatmul + SwiGLU + DynamicQuant) vs fused npu_grouped_matmul_swiglu_quant.

Runs on Ascend 910B with identical W8A8 inputs, weights (FRACTAL_NZ), and expert token counts,
checks numerical consistency, reports NPU Event latencies, and prints PipeUtilization for both.
"""

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path


def benchmark(torch, call, warmup, repeat):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    events, wall = [], []
    for _ in range(repeat):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        before = time.perf_counter_ns()
        s.record()
        call()
        e.record()
        torch.npu.synchronize()
        wall.append((time.perf_counter_ns() - before) / 1000.0)
        events.append(s.elapsed_time(e) * 1000.0)
    return {
        'event_median_us': statistics.median(events),
        'wall_median_us': statistics.median(wall),
    }


def print_kernel_csv(label, csv_path: Path):
    rows = []
    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            rows.append(r)
    if not rows:
        return
    def gc(r, *cands):
        for c in cands:
            if c in r and r[c] not in ('', 'N/A', None):
                return r[c]
        return '-'
    print(f'\n=== PipeUtilization: {label} ({csv_path.name}) ===', flush=True)
    header = (
        f"{'#':>2} | {'Kernel Name':<40} | {'Dur(us)':>8} | "
        f"{'AIC_MAC':>7} | {'AIC_MT2':>7} | {'FIXP':>6} | {'AIV_VEC':>7} | {'AIV_MT2':>7} | {'AIV_MT3':>7}"
    )
    print(header, flush=True)
    print('-' * len(header), flush=True)
    for i, r in enumerate(rows, 1):
        print(
            f"{i:>2d} | {gc(r, 'Name', 'Op Name')[:40]:<40} | {gc(r, 'Duration(us)', 'Task Duration(us)'):>8} | "
            f"{gc(r, 'aic_mac_ratio', 'mac_ratio'):>7} | {gc(r, 'aic_mte2_ratio', 'mte2_ratio'):>7} | "
            f"{gc(r, 'aic_fixpipe_ratio', 'fixpipe_ratio'):>6} | {gc(r, 'aiv_vec_ratio', 'vec_ratio'):>7} | "
            f"{gc(r, 'aiv_mte2_ratio'):>7} | {gc(r, 'aiv_mte3_ratio', 'mte3_ratio'):>7}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-experts', type=int, default=64, help='local experts (64 = EP4 card of DeepSeek-V3)')
    parser.add_argument('--total-tokens', type=int, nargs='+', default=[128, 1024],
                        help='total routed tokens across local experts (e.g. 128 for decode, 1024 for prefill)')
    parser.add_argument('--hidden-size', type=int, default=7168)
    parser.add_argument('--intermediate-size', type=int, default=2048)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeat', type=int, default=20)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--profile-dir', type=Path, default=Path('prof_gmm_swiglu_quant'))
    parser.add_argument('--output', type=Path, default=Path('gmm_swiglu_quant_ab.json'))
    args = parser.parse_args()

    import torch
    import torch_npu

    device = torch.device('npu:0')
    torch.npu.set_device(device)
    torch.manual_seed(args.seed)

    e = args.num_experts
    k = args.hidden_size
    n2 = 2 * args.intermediate_size

    print(f'device={torch.npu.get_device_name(device)} E={e} K={k} 2*I={n2}', flush=True)
    w_nd = torch.randint(-32, 32, (e, k, n2), dtype=torch.int8, device=device)
    try:
        w_nz = torch_npu.npu_format_cast(w_nd, 29)  # ACL_FORMAT_FRACTAL_NZ
        nz_ok = True
    except Exception:
        w_nz = w_nd
        nz_ok = False
    w_scale_f32 = torch.full((e, n2), 0.005, dtype=torch.float32, device=device)
    w_scale_bf16 = w_scale_f32.to(torch.bfloat16)
    print(f'[init] weight FRACTAL_NZ cast={nz_ok}', flush=True)

    # Probe scale dtype for unfused npu_grouped_matmul
    test_x = torch.randint(-32, 32, (4, k), dtype=torch.int8, device=device)
    test_xs = torch.full((4,), 0.01, dtype=torch.float32, device=device)
    test_gl = torch.zeros((e,), dtype=torch.int64, device=device)
    test_gl[0] = 4
    unfused_scale = w_scale_bf16
    for cand in (w_scale_bf16, w_scale_f32):
        try:
            torch_npu.npu_grouped_matmul(
                x=[test_x], weight=[w_nd], scale=[cand], per_token_scale=[test_xs],
                group_list=test_gl, split_item=2, group_type=0, group_list_type=1,
                output_dtype=torch.bfloat16,
            )
            unfused_scale = cand
            break
        except RuntimeError:
            continue

    report = {'device': torch.npu.get_device_name(device), 'E': e, 'K': k, '2I': n2, 'nz_ok': nz_ok, 'runs': []}

    with torch.inference_mode():
        for idx, m_tot in enumerate(args.total_tokens):
            print(f'\n--- total_tokens={m_tot} ---', flush=True)
            # Generate realistic slightly skewed expert counts summing to m_tot
            rng = torch.Generator().manual_seed(args.seed + m_tot)
            assign = torch.randint(0, e, (m_tot,), generator=rng)
            counts = torch.bincount(assign, minlength=e).to(torch.int64).to(device)
            cumsum = torch.cumsum(counts, dim=0).to(torch.int64)

            x_bf16 = torch.randn(m_tot, k, dtype=torch.bfloat16, device=device) * (1.0 / math.sqrt(k))
            x_q, x_scale = torch_npu.npu_dynamic_quant(x_bf16)

            def unfused_call():
                gate_up = torch_npu.npu_grouped_matmul(
                    x=[x_q], weight=[w_nd], scale=[unfused_scale], per_token_scale=[x_scale],
                    group_list=counts, split_item=2, group_type=0, group_list_type=1,
                    output_dtype=torch.bfloat16,
                )[0]
                act = torch_npu.npu_swiglu(gate_up, dim=-1)
                return torch_npu.npu_dynamic_quant(act)

            # Try fused npu_grouped_matmul_swiglu_quant with NZ weight (fallback ND) and cumsum group_list
            fused_cfg = None
            fused_err = None
            for w_try, w_label in ((w_nz, 'nz'), (w_nd, 'nd')):
                for gl_try, gl_label in ((cumsum, 'cumsum'), (counts, 'counts')):
                    for ws_try, ws_label in ((w_scale_f32, 'fp32'), (w_scale_bf16, 'bf16')):
                        try:
                            out_f = torch_npu.npu_grouped_matmul_swiglu_quant(
                                x_q, w_try, gl_try, ws_try, x_scale
                            )
                            fused_cfg = (w_try, gl_try, ws_try, f'w={w_label},gl={gl_label},ws={ws_label}')
                            break
                        except Exception as exc:
                            fused_err = f'{type(exc).__name__}: {exc}'
                    if fused_cfg:
                        break
                if fused_cfg:
                    break

            u_q, u_s = unfused_call()
            u_deq = u_q.float() * u_s.unsqueeze(-1).float()
            u_time = benchmark(torch, unfused_call, args.warmup, args.repeat)
            print(f"unfused (GMM+SwiGLU+DynQuant): {u_time['event_median_us']:.2f} us", flush=True)

            entry = {'total_tokens': m_tot, 'unfused': u_time}

            if fused_cfg is None:
                print(f'fused FAILED: {fused_err}', flush=True)
                entry['fused'] = {'error': fused_err}
            else:
                w_use, gl_use, ws_use, cfg_str = fused_cfg

                def fused_call():
                    return torch_npu.npu_grouped_matmul_swiglu_quant(x_q, w_use, gl_use, ws_use, x_scale)

                f_out = fused_call()
                f_q, f_s = f_out[0], f_out[1]
                f_deq = f_q.float() * f_s.unsqueeze(-1).float()
                cos = torch.nn.functional.cosine_similarity(
                    u_deq.reshape(-1), f_deq.reshape(-1), dim=0
                ).item()
                max_err = (u_deq - f_deq).abs().max().item()
                f_time = benchmark(torch, fused_call, args.warmup, args.repeat)
                speedup = u_time['event_median_us'] / f_time['event_median_us']
                print(
                    f"fused   (npu_grouped_matmul_swiglu_quant [{cfg_str}]): "
                    f"{f_time['event_median_us']:.2f} us  speedup={speedup:.3f}x  cos={cos:.5f}  max_err={max_err:.4f}",
                    flush=True,
                )
                entry['fused'] = {
                    **f_time,
                    'config': cfg_str,
                    'cosine_sim_vs_unfused': cos,
                    'max_abs_err_vs_unfused': max_err,
                    'speedup': speedup,
                }

                # Profile the first case for side-by-side PipeUtilization
                if idx == 0:
                    aic_enum = getattr(torch_npu.profiler, 'AiCMetrics', None) or getattr(
                        torch_npu.profiler, 'AiCoreMetrics'
                    )
                    exp_cfg = torch_npu.profiler._ExperimentalConfig(
                        aic_metrics=aic_enum.PipeUtilization,
                        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                        l2_cache=False,
                    )
                    for tag, fn in (('unfused', unfused_call), ('fused', fused_call)):
                        pdir = args.profile_dir / f'm{m_tot}_{tag}_{time.strftime("%H%M%S")}'
                        with torch_npu.profiler.profile(
                            activities=[
                                torch_npu.profiler.ProfilerActivity.CPU,
                                torch_npu.profiler.ProfilerActivity.NPU,
                            ],
                            experimental_config=exp_cfg,
                            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
                        ):
                            fn()
                            torch.npu.synchronize()
                        csvs = sorted(pdir.rglob('kernel_details.csv'))
                        if csvs:
                            print_kernel_csv(f'm={m_tot} {tag}', csvs[0])

            report['runs'].append(entry)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')

    print(f'\nSaved {args.output}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())

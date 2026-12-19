"""Compile, verify, and benchmark Subgraph 4: DeepSeek-V3 W8A8 MoE GroupedFFN + SwiGLU + WeightedCombine
across 3 realistic serving regimes (Low-Batch Decode, Speculative Decode, Chunked Prefill)
with realistic Zipf-imbalanced expert routing on Ascend 910B2C.

Subgraph 4 compute flow (E_local=16 experts, TopK=8, M=8*T routed tokens, H=7168, Inter=2048):
  (moe_in_q [M, 7168], moe_in_sc [M], group_list [16], topk_w [T, 8], r2_plus_sh [T, 7168])
    --> W8A8 GroupedMatmul W13 (Zipf-imbalanced group_list!)
    --> [Fusion 1] SwiGLU + Per-Token DynamicQuant  (Agent FusedSwiGluDynamicQuant vs Official 2-op)
    --> W8A8 GroupedMatmul W2
    --> [Fusion 2] TopK Weighted Sum + Residual Add (Agent FusedTopkWeightedAdd vs Official mul+sum+add)

Run on Ascend 910B2C:
  python -u npubench_deepseek_gen/benchmark_moe_subgraph_serving_trace.py \
    --npubench-dir /inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench
"""

import argparse
import ctypes
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MOE_FUSED_OPS = ["FusedSwiGluDynamicQuant", "FusedTopkWeightedAdd"]

REGIMES = [
    ("Regime1_LowBatch_Decode", [1, 3, 7, 13]),
    ("Regime2_Spec_Decode",     [32, 53, 64, 96, 128]),
    ("Regime3_ChunkedPrefill",  [271, 527, 783, 1039]),
]

GRAPH_BUCKETS = [16, 32, 64, 128]


def tail_file(path: str, max_lines: int = 60) -> str:
    p = Path(path)
    if not p.is_file():
        return f"(log file not found: {path})"
    return "\n".join(p.read_text(encoding="utf-8", errors="replace").splitlines()[-max_lines:])


def make_zipf_group_list(total_tokens: int, num_experts: int, alpha: float = 1.15):
    """Realistic skewed Zipf expert token distribution (hot experts + sparse/empty tail experts)."""
    weights = [1.0 / ((i + 1) ** alpha) for i in range(num_experts)]
    w_sum = sum(weights)
    counts = [int(math.floor(total_tokens * w / w_sum)) for w in weights]
    rem = total_tokens - sum(counts)
    for i in range(rem):
        counts[i % num_experts] += 1
    return counts


def pick_bucket(t_val: int):
    for b in GRAPH_BUCKETS:
        if t_val <= b:
            return b
    return None


def load_so_module(so_path: str):
    spec = importlib.util.spec_from_file_location("kernel_gen_ops", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_benchmark_worker(args):
    # Preload both custom opapi libraries with distinct DT_SONAMEs into RTLD_GLOBAL
    if args.opapi_swiglu and Path(args.opapi_swiglu).is_file():
        ctypes.CDLL(args.opapi_swiglu, mode=ctypes.RTLD_GLOBAL)
    if args.opapi_topk and Path(args.opapi_topk).is_file():
        src_p = Path(args.opapi_topk)
        patched_p = src_p.parent / "libcust_opap2.so"
        tmp_p = src_p.parent / f"libcust_opap2.so.tmp.{os.getpid()}"
        tmp_p.write_bytes(src_p.read_bytes().replace(b"libcust_opapi.so", b"libcust_opap2.so"))
        os.replace(tmp_p, patched_p)
        ctypes.CDLL(str(patched_p), mode=ctypes.RTLD_GLOBAL)

    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    dtype = torch.float16

    mod_fused = load_so_module(args.so_topk)
    agent_swiglu_quant = mod_fused.fused_swi_glu_dynamic_quant
    agent_topk_weighted_add = mod_fused.fused_topk_weighted_add

    H = 7168
    Inter = 2048
    E = args.num_experts
    TopK = args.topk_experts

    torch.manual_seed(42)
    wmoe13_i8 = torch.randint(-64, 64, (E, H, Inter * 2), dtype=torch.int8, device=device)
    smoe13 = torch.full((E, Inter * 2), 0.01, dtype=torch.float32, device=device)
    wmoe2_i8 = torch.randint(-64, 64, (E, Inter, H), dtype=torch.int8, device=device)
    smoe2 = torch.full((E, H), 0.01, dtype=torch.float32, device=device)

    def time_fn(fn, warmup=args.warmup, repeat=args.repeat):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.npu.synchronize(device)
        return (time.perf_counter() - t0) * 1e6 / repeat

    # ---------------- 1. Standalone FusedTopkWeightedAdd Verification & Speedup ----------------
    print("\n[2/3] Standalone FusedTopkWeightedAdd Verification & Speedup (TopK=8, H=7168, FP16)...", flush=True)
    print(f"{'T':>5} | {'M=8T':>6} | {'RelErr':>9} | {'Off(3op) us':>11} | {'Agent(1op) us':>13} | {'Speedup':>8}", flush=True)
    print("-" * 66, flush=True)
    standalone_rows = []
    for t_val in (1, 7, 16, 64, 271, 527, 1039):
        x3 = (torch.randn(t_val, TopK, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
        w2 = torch.softmax(torch.randn(t_val, TopK, dtype=torch.float32, device=device), dim=-1).to(dtype)
        res = (torch.randn(t_val, H, dtype=torch.float32, device=device) * 0.2).to(dtype)

        def off_combine():
            return res + (x3 * w2.unsqueeze(-1)).sum(dim=1)

        def ag_combine():
            return agent_topk_weighted_add(x3, w2, res)

        ref_y = off_combine()
        ag_y = ag_combine()
        rel = (torch.norm(ref_y.float() - ag_y.float()) / (torch.norm(ref_y.float()) + 1e-6)).item()

        t_off = time_fn(off_combine, warmup=10, repeat=50)
        t_ag = time_fn(ag_combine, warmup=10, repeat=50)
        print(f"{t_val:>5d} | {t_val*TopK:>6d} | {rel:>9.2e} | {t_off:>11.2f} | {t_ag:>13.2f} | {t_off/t_ag:>7.2f}x", flush=True)
        standalone_rows.append({"T": t_val, "rel_err": rel, "off_us": t_off, "agent_us": t_ag, "speedup": t_off / t_ag})

    # ---------------- 2. Full Subgraph 4: MoE GroupedFFN + SwiGLU + WeightedCombine ----------------
    def official_moe_subgraph(moe_in_q, moe_in_sc, group_list_i64, topk_w, res_in):
        t_val = res_in.shape[0]
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_i64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        act = torch_npu.npu_swiglu(gmm1, dim=-1)
        act_q, act_sc = torch_npu.npu_dynamic_quant(act)
        gmm2 = torch_npu.npu_grouped_matmul(
            [act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[act_sc],
            group_list=group_list_i64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_out = (gmm2.view(t_val, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return res_in + moe_out

    def agent_moe_subgraph(moe_in_q, moe_in_sc, group_list_i64, topk_w, res_in):
        t_val = res_in.shape[0]
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_i64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        act_q, act_sc = agent_swiglu_quant(gmm1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[act_sc],
            group_list=group_list_i64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        return agent_topk_weighted_add(gmm2.view(t_val, TopK, H), topk_w, res_in)

    # Pre-capture bucketed ACLGraphs for T <= 128
    def build_bucket_graphs(sub_fn):
        graphs = {}
        for b in GRAPH_BUCKETS:
            m_b = b * TopK
            st_q = torch.zeros((m_b, H), dtype=torch.int8, device=device)
            st_sc = torch.full((m_b,), 0.01, dtype=torch.float32, device=device)
            st_gl = torch.tensor(make_zipf_group_list(m_b, E), dtype=torch.int64, device=device)
            st_w = torch.full((b, TopK), 1.0 / TopK, dtype=dtype, device=device)
            st_res = torch.zeros((b, H), dtype=dtype, device=device)
            st_out = torch.empty((b, H), dtype=dtype, device=device)

            for _ in range(4):
                st_out.copy_(sub_fn(st_q, st_sc, st_gl, st_w, st_res))
            torch.npu.synchronize(device)

            g = torch.npu.NPUGraph()
            stream = torch.npu.Stream(device=device)
            with torch.npu.stream(stream):
                for _ in range(2):
                    st_out.copy_(sub_fn(st_q, st_sc, st_gl, st_w, st_res))
            stream.synchronize()
            with torch.npu.graph(g, stream=stream):
                out_tmp = sub_fn(st_q, st_sc, st_gl, st_w, st_res)
                st_out.copy_(out_tmp)
            torch.npu.synchronize(device)
            graphs[b] = (g, st_q, st_sc, st_gl, st_w, st_res, st_out)
        return graphs

    print("\n[3/3] Capturing bucketed ACLGraphs & Benchmarking Full Subgraph 4 (Zipf-Imbalanced MoE, E=%d, TopK=%d)..." % (E, TopK), flush=True)
    off_graphs = build_bucket_graphs(official_moe_subgraph)
    ag_graphs = build_bucket_graphs(agent_moe_subgraph)

    def run_bucketed(graphs, eager_fn, moe_in_q, moe_in_sc, gl_i64, topk_w, res_in):
        t_val = res_in.shape[0]
        b = pick_bucket(t_val)
        if b is None:
            return eager_fn(moe_in_q, moe_in_sc, gl_i64, topk_w, res_in)
        g, st_q, st_sc, st_gl, st_w, st_res, st_out = graphs[b]
        m_val = t_val * TopK
        st_q[:m_val].copy_(moe_in_q)
        st_sc[:m_val].copy_(moe_in_sc)
        st_w[:t_val].copy_(topk_w)
        st_res[:t_val].copy_(res_in)
        g.replay()
        return st_out[:t_val]

    print(
        f"\n=== Subgraph 4: DeepSeek-V3 W8A8 MoE Subgraph Across Realistic Serving Regimes (E={E}, TopK={TopK}, Zipf) ===",
        flush=True,
    )
    hdr = (
        f"{'Regime':<24} | {'T':>4} | {'M=8T':>5} | {'Bkt':>4} | {'RelErr':>8} | "
        f"{'OffEag(us)':>10} | {'OffGrp(us)':>10} | {'AgEag(us)':>9} | {'AgGrp(us)':>9} | "
        f"{'AgE/OffE':>8} | {'AgG/OffG':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    rows = []
    regime_stats = {}
    for reg_name, t_list in REGIMES:
        reg_rows = []
        for t_val in t_list:
            m_val = t_val * TopK
            moe_in_q = torch.randint(-64, 64, (m_val, H), dtype=torch.int8, device=device)
            moe_in_sc = torch.full((m_val,), 0.01, dtype=torch.float32, device=device)
            counts = make_zipf_group_list(m_val, E)
            gl_i64 = torch.tensor(counts, dtype=torch.int64, device=device)
            topk_w = torch.softmax(torch.randn(t_val, TopK, dtype=torch.float32, device=device), dim=-1).to(dtype)
            res_in = (torch.randn(t_val, H, dtype=torch.float32, device=device) * 0.2).to(dtype)

            ref_out = official_moe_subgraph(moe_in_q, moe_in_sc, gl_i64, topk_w, res_in)
            ag_out = agent_moe_subgraph(moe_in_q, moe_in_sc, gl_i64, topk_w, res_in)
            rel_err = (torch.norm(ref_out.float() - ag_out.float()) / (torch.norm(ref_out.float()) + 1e-6)).item()

            rep = args.repeat if t_val <= 128 else max(20, args.repeat // 3)
            t_oe = time_fn(lambda: official_moe_subgraph(moe_in_q, moe_in_sc, gl_i64, topk_w, res_in), warmup=8, repeat=rep)
            t_og = time_fn(lambda: run_bucketed(off_graphs, official_moe_subgraph, moe_in_q, moe_in_sc, gl_i64, topk_w, res_in), warmup=8, repeat=rep)
            t_ae = time_fn(lambda: agent_moe_subgraph(moe_in_q, moe_in_sc, gl_i64, topk_w, res_in), warmup=8, repeat=rep)
            t_ag = time_fn(lambda: run_bucketed(ag_graphs, agent_moe_subgraph, moe_in_q, moe_in_sc, gl_i64, topk_w, res_in), warmup=8, repeat=rep)

            b = pick_bucket(t_val)
            b_str = str(b) if b is not None else "Eag"
            sp_e = t_oe / t_ae
            sp_g = t_og / t_ag
            print(
                f"{reg_name:<24} | {t_val:>4d} | {m_val:>5d} | {b_str:>4} | {rel_err:>8.2e} | "
                f"{t_oe:>10.2f} | {t_og:>10.2f} | {t_ae:>9.2f} | {t_ag:>9.2f} | "
                f"{sp_e:>7.2f}x | {sp_g:>7.2f}x",
                flush=True,
            )
            r = {
                "regime": reg_name, "T": t_val, "M": m_val, "bucket": b, "rel_err": rel_err,
                "off_eager_us": t_oe, "off_graph_us": t_og, "agent_eager_us": t_ae, "agent_graph_us": t_ag,
                "speedup_eager": sp_e, "speedup_graph": sp_g,
            }
            rows.append(r)
            reg_rows.append(r)

        avg_oe = sum(x["off_eager_us"] for x in reg_rows) / len(reg_rows)
        avg_og = sum(x["off_graph_us"] for x in reg_rows) / len(reg_rows)
        avg_ae = sum(x["agent_eager_us"] for x in reg_rows) / len(reg_rows)
        avg_ag = sum(x["agent_graph_us"] for x in reg_rows) / len(reg_rows)
        regime_stats[reg_name] = {
            "avg_off_eager_us": avg_oe, "avg_off_graph_us": avg_og,
            "avg_agent_eager_us": avg_ae, "avg_agent_graph_us": avg_ag,
            "avg_speedup_eager": avg_oe / avg_ae, "avg_speedup_graph": avg_og / avg_ag,
        }

    print("\n=== Subgraph 4 Per-Regime Average Summary ===", flush=True)
    sh = f"{'Regime':<24} | {'OffEag(us)':>10} | {'OffGrp(us)':>10} | {'AgEag(us)':>9} | {'AgGrp(us)':>9} | {'AgE/OffE':>8} | {'AgG/OffG':>8}"
    print(sh, flush=True)
    print("-" * len(sh), flush=True)
    for reg_name, st in regime_stats.items():
        print(
            f"{reg_name:<24} | {st['avg_off_eager_us']:>10.2f} | {st['avg_off_graph_us']:>10.2f} | "
            f"{st['avg_agent_eager_us']:>9.2f} | {st['avg_agent_graph_us']:>9.2f} | "
            f"{st['avg_speedup_eager']:>7.2f}x | {st['avg_speedup_graph']:>7.2f}x",
            flush=True,
        )

    Path(args.output).write_text(
        json.dumps({"standalone": standalone_rows, "rows": rows, "regime_summary": regime_stats}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved JSON to: {args.output}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--npubench-dir",
        type=Path,
        default=Path("/inspire/sj-ssd3/global_user/260108540217/npu-profile-upload/NPUKernelBench"),
    )
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/npubench_moe_subgraph"))
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--topk-experts", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", default="/tmp/moe_subgraph_serving_trace.json")
    # Internal worker args
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--so-topk", default="", help=argparse.SUPPRESS)
    parser.add_argument("--opapi-swiglu", default="", help=argparse.SUPPRESS)
    parser.add_argument("--opapi-topk", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        run_benchmark_worker(args)
        return 0

    npubench_dir = args.npubench_dir.resolve()
    fused_tasks_root = Path(__file__).resolve().parent / "fused_tasks"

    if "ASCEND_HOME_PATH" not in os.environ:
        for cand in ("/usr/local/Ascend/ascend-toolkit/latest", "/usr/local/Ascend/cann"):
            if Path(cand).is_dir():
                os.environ["ASCEND_HOME_PATH"] = cand
                break

    if not args.skip_compile:
        if args.work_dir.exists():
            shutil.rmtree(args.work_dir)
        args.work_dir.mkdir(parents=True)
    else:
        args.work_dir.mkdir(parents=True, exist_ok=True)

    cfg_name = ".moe_subgraph_config.yaml"
    (npubench_dir / cfg_name).write_text(
        f'run_dir: "{(args.work_dir / "runs").resolve()}"\n'
        f'src_dir: "src"\nlog_dir: "log"\nbuild_dir: "build"\nencoding: "utf-8"\n'
        f'n_sample: 1\nn_case: 1\nshow_result_log_file: False\n'
        f'static_shape_mode: False\nkernel_only_mode: True\n'
        f'chat:\n  active: False\n  api_model: "vllm"\n  api_max_retries: 1\n'
        f'  api_retry_delay: 1\n  model_path: ""\n  num_processes: 1\n'
        f'  timeout: 600\n  temperature: 0.0\n  max_tokens: 16384\n'
        f'compile:\n  mode: "msopgen"\n  common_dir: "{(npubench_dir / "libs/common_include").resolve()}"\n'
        f'  timeout: 400\n  num_processes: 2\n'
        f'eval:\n  verbose: False\n  gpu_devices: [{args.device}]\n'
        f'  num_perf_trials: 100\n  num_correct_trials: 1\n'
        f'  max_rel_error: 0.01\n  max_abs_error: 0.01\n'
        f'  timeout_perf: 120\n  timeout_precision: 300\n',
        encoding="utf-8",
    )

    sys.path.insert(0, str(npubench_dir))
    old_cwd = os.getcwd()
    os.chdir(npubench_dir)
    sys.argv = [sys.argv[0], "-config", cfg_name, "-test_mode", "dynamic", "-template_mode", "kernel_only"]

    from framework.task_object import TaskObject
    from framework.batch_compile import batch_compile

    task_objs = {}
    task_list = []
    for op in MOE_FUSED_OPS:
        src_task = fused_tasks_root / "level2" / "Fusion" / op
        dst_task = args.work_dir / "tasks" / "level2" / "Fusion" / op
        if not args.skip_compile:
            if dst_task.exists():
                shutil.rmtree(dst_task)
            shutil.copytree(src_task, dst_task)
        t = TaskObject(str(dst_task.resolve()), sample_id=0)
        task_objs[op] = t
        task_list.append(t)

    if not args.skip_compile:
        print("[1/3] Compiling Agent MoE Fused Ascend C Ops (FusedSwiGluDynamicQuant + FusedTopkWeightedAdd)...", flush=True)
        batch_compile(task_list)

    for op in MOE_FUSED_OPS:
        t = task_objs[op]
        ok = bool(t.check_compile_success()[0])
        print(f"  COMPILE {op:<28}: {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            print(f"--- Compile log tail ({t.compile_log_path}) ---", flush=True)
            print(tail_file(t.compile_log_path, 60), flush=True)
            os.chdir(old_cwd)
            return 1

    os.chdir(old_cwd)

    opp_paths = []
    ld_paths = []
    opapi_paths = {}
    so_topk = ""
    for op in MOE_FUSED_OPS:
        t = task_objs[op]
        lib_path = t.find_custom_lib_path(t.src_path)
        if lib_path:
            opp_paths.append(lib_path)
            ld_paths.append(str(Path(lib_path) / "op_api" / "lib"))
            opapi_paths[op] = str((Path(lib_path) / "op_api" / "lib" / "libcust_opapi.so").resolve())
        if op == "FusedTopkWeightedAdd":
            so_matches = sorted(Path(t.build_path).glob("kernel_gen_ops.*.so"))
            if not so_matches:
                raise RuntimeError(f"Missing kernel_gen_ops.*.so in {t.build_path}")
            so_topk = str(so_matches[0].resolve())

    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = ":".join(opp_paths) + (":" + env["ASCEND_CUSTOM_OPP_PATH"] if env.get("ASCEND_CUSTOM_OPP_PATH") else "")
    env["LD_LIBRARY_PATH"] = ":".join(ld_paths) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    cmd = [
        sys.executable, "-u", str(Path(__file__).resolve()),
        "--worker",
        "--so-topk", so_topk,
        "--opapi-swiglu", opapi_paths.get("FusedSwiGluDynamicQuant", ""),
        "--opapi-topk", opapi_paths.get("FusedTopkWeightedAdd", ""),
        "--num-experts", str(args.num_experts),
        "--topk-experts", str(args.topk_experts),
        "--warmup", str(args.warmup),
        "--repeat", str(args.repeat),
        "--device", str(args.device),
        "--output", str(args.output),
    ]
    proc = subprocess.run(cmd, env=env, text=True, timeout=600)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

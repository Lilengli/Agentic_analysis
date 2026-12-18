"""Benchmark DeepSeek-V3 W8A8 Residual-Norm-FFN Fused Subgraph under Realistic Serving Regimes
(Low-Batch Decode, Speculative Decode, and Continuous Batching + Chunked Prefill) on Ascend 910B2C.

Compares 3 lines on identical dynamic inputs:
  1. Official_Fused_Eager         : Huawei CANN fused ops (npu_add_rms_norm + npu_dequant_swiglu_quant / npu_swiglu)
  2. Official_Fused_BucketedGraph : Huawei CANN fused ops + vLLM-style bucketed ACLGraph ([16,32,64,128,256], >256 Eager)
  3. Agent_Fused (Eager & Graph)  : Agent 3-in-1 FusedAddRmsNormDynamicQuant + 2-in-1 FusedSwiGluDynamicQuant

Prerequisites:
  /tmp/npubench_agent_fused_w8a8 must already contain compiled Agent fused ops
  (run benchmark_agent_fused_w8a8_layer.py once first if on a fresh container).

Run on Ascend 910B2C:
  python -u npubench_deepseek_gen/benchmark_fused_subgraph_serving_trace.py
"""

import argparse
import ctypes
import importlib.util
import json
import os
import time
from pathlib import Path

REGIMES = [
    ("Regime1_LowBatch_Decode", [1, 3, 7, 13]),
    ("Regime2_Spec_Decode",     [32, 53, 64, 96, 128]),
    ("Regime3_ChunkedPrefill",  [271, 527, 783, 1039]),
]

GRAPH_BUCKETS = [16, 32, 64, 128, 256]


def discover_agent_artifacts(work_dir: Path):
    base = work_dir / "runs" / "msopgen" / "lvl2" / "Fusion"
    norm_dir = base / "FusedAddRmsNormDynamicQuant" / "sample0"
    swi_dir = base / "FusedSwiGluDynamicQuant" / "sample0"

    so_list = sorted(swi_dir.rglob("kernel_gen_ops*.so"))
    if not so_list:
        raise FileNotFoundError(
            f"Compiled Agent fused .so not found under {swi_dir}. "
            "Please run benchmark_agent_fused_w8a8_layer.py once first."
        )
    opapi_norm_list = sorted(norm_dir.rglob("libcust_opapi.so"))
    opapi_swi_list = sorted(swi_dir.rglob("libcust_opapi.so"))
    if not opapi_norm_list or not opapi_swi_list:
        raise FileNotFoundError("libcust_opapi.so not found for one or both Agent fused ops.")

    opapi_norm = opapi_norm_list[0].resolve()
    opapi_swi = opapi_swi_list[0].resolve()
    opp_norm = str(opapi_norm.parent.parent.parent)
    opp_swi = str(opapi_swi.parent.parent.parent)
    return str(so_list[0].resolve()), str(opapi_norm), str(opapi_swi), [opp_norm, opp_swi]


def preload_dual_opapi(opapi_norm: str, opapi_swiglu: str, opp_paths: list):
    existing = os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")
    os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join(opp_paths) + (":" + existing if existing else "")

    ctypes.CDLL(opapi_norm, mode=ctypes.RTLD_GLOBAL)
    src_p = Path(opapi_swiglu)
    patched_p = src_p.parent / "libcust_opap2.so"
    if not patched_p.is_file():
        tmp_p = src_p.parent / f"libcust_opap2.so.tmp.{os.getpid()}"
        tmp_p.write_bytes(src_p.read_bytes().replace(b"libcust_opapi.so", b"libcust_opap2.so"))
        os.replace(tmp_p, patched_p)
    ctypes.CDLL(str(patched_p), mode=ctypes.RTLD_GLOBAL)


def load_so_module(so_path: str):
    spec = importlib.util.spec_from_file_location("kernel_gen_ops", so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pick_bucket(t_val: int):
    for b in GRAPH_BUCKETS:
        if t_val <= b:
            return b
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/npubench_agent_fused_w8a8")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--repeat", type=int, default=80)
    parser.add_argument("--output", default="/tmp/fused_subgraph_serving_trace.json")
    args = parser.parse_args()

    so_swiglu, opapi_norm, opapi_swiglu, opp_paths = discover_agent_artifacts(Path(args.work_dir))
    preload_dual_opapi(opapi_norm, opapi_swiglu, opp_paths)

    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    dtype = torch.float16

    mod_fused = load_so_module(so_swiglu)
    agent_add_rmsnorm_quant = mod_fused.fused_add_rms_norm_dynamic_quant
    agent_swiglu_quant = mod_fused.fused_swi_glu_dynamic_quant

    H = 7168
    Inter = 2048
    eps = 1e-6

    torch.manual_seed(42)
    gamma = torch.ones(H, dtype=dtype, device=device)
    w13_i8 = torch.randint(-64, 64, (H, Inter * 2), dtype=torch.int8, device=device)
    s13_f32 = torch.full((Inter * 2,), 0.01, dtype=torch.float32, device=device)
    w2_i8 = torch.randint(-64, 64, (Inter, H), dtype=torch.int8, device=device)
    s2_f32 = torch.full((H,), 0.01, dtype=torch.float32, device=device)

    # Probe whether Huawei official npu_dequant_swiglu_quant works directly with int32 quant_matmul
    use_dequant_swiglu_quant = False
    if hasattr(torch_npu, "npu_dequant_swiglu_quant"):
        try:
            px = torch.randint(-32, 32, (16, H), dtype=torch.int8, device=device)
            psc = torch.full((16,), 0.01, dtype=torch.float32, device=device)
            p_i32 = torch_npu.npu_quant_matmul(px, w13_i8, None, output_dtype=torch.int32)
            pq, pqs = torch_npu.npu_dequant_swiglu_quant(
                p_i32, weight_scale=s13_f32, activation_scale=psc,
                bias=None, quant_scale=None, quant_offset=None,
                group_index=None, activate_left=True, quant_mode=1,
            )
            _ = torch_npu.npu_quant_matmul(pq, w2_i8, s2_f32, pertoken_scale=pqs, output_dtype=dtype)
            torch.npu.synchronize(device)
            use_dequant_swiglu_quant = True
        except Exception as e:
            print(f"[probe] npu_dequant_swiglu_quant fallback to npu_swiglu+npu_dynamic_quant ({type(e).__name__}: {e})", flush=True)

    print(
        f"[config] DeepSeek-V3 W8A8 Residual-Norm-FFN Subgraph (H={H}, Inter={Inter}, FP16/INT8)\n"
        f"         Official Fused SwiGLU path: {'npu_dequant_swiglu_quant (INT32 fused)' if use_dequant_swiglu_quant else 'npu_swiglu + npu_dynamic_quant'}\n"
        f"         ACLGraph Buckets: {GRAPH_BUCKETS} (T > {GRAPH_BUCKETS[-1]} falls back to Eager)",
        flush=True,
    )

    def official_fused_subgraph(o_in, res_in):
        x_norm, _, r2 = torch_npu.npu_add_rms_norm(o_in, res_in, gamma, epsilon=eps)
        x_q, x_sc = torch_npu.npu_dynamic_quant(x_norm)
        if use_dequant_swiglu_quant:
            g13_i32 = torch_npu.npu_quant_matmul(x_q, w13_i8, None, output_dtype=torch.int32)
            act_q, act_sc = torch_npu.npu_dequant_swiglu_quant(
                g13_i32, weight_scale=s13_f32, activation_scale=x_sc,
                bias=None, quant_scale=None, quant_offset=None,
                group_index=None, activate_left=True, quant_mode=1,
            )
        else:
            g13 = torch_npu.npu_quant_matmul(x_q, w13_i8, s13_f32, pertoken_scale=x_sc, output_dtype=dtype)
            act = torch_npu.npu_swiglu(g13, dim=-1)
            act_q, act_sc = torch_npu.npu_dynamic_quant(act)
        ffn_out = torch_npu.npu_quant_matmul(act_q, w2_i8, s2_f32, pertoken_scale=act_sc, output_dtype=dtype)
        return r2 + ffn_out

    def agent_fused_subgraph(o_in, res_in):
        x_q, x_sc, r2 = agent_add_rmsnorm_quant(o_in, res_in, gamma, eps)
        g13 = torch_npu.npu_quant_matmul(x_q, w13_i8, s13_f32, pertoken_scale=x_sc, output_dtype=dtype)
        act_q, act_sc = agent_swiglu_quant(g13)
        ffn_out = torch_npu.npu_quant_matmul(act_q, w2_i8, s2_f32, pertoken_scale=act_sc, output_dtype=dtype)
        return r2 + ffn_out

    def time_eager(fn):
        for _ in range(args.warmup):
            fn()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(args.repeat):
            fn()
        torch.npu.synchronize(device)
        return (time.perf_counter() - t0) * 1e6 / args.repeat

    # Pre-capture bucketed ACLGraphs (simulate vLLM static graph buckets + input copy)
    def build_bucket_graphs(sub_fn):
        graphs = {}
        for b in GRAPH_BUCKETS:
            static_o = torch.zeros((b, H), dtype=dtype, device=device)
            static_r = torch.zeros((b, H), dtype=dtype, device=device)
            static_out = torch.empty((b, H), dtype=dtype, device=device)
            for _ in range(5):
                static_out.copy_(sub_fn(static_o, static_r))
            torch.npu.synchronize(device)

            g = torch.npu.NPUGraph()
            stream = torch.npu.Stream(device=device)
            with torch.npu.stream(stream):
                for _ in range(2):
                    static_out.copy_(sub_fn(static_o, static_r))
            stream.synchronize()
            with torch.npu.graph(g, stream=stream):
                out_tmp = sub_fn(static_o, static_r)
                static_out.copy_(out_tmp)
            torch.npu.synchronize(device)
            graphs[b] = (g, static_o, static_r, static_out)
        return graphs

    print("[setup] Capturing bucketed ACLGraphs for Official_Fused and Agent_Fused...", flush=True)
    off_graphs = build_bucket_graphs(official_fused_subgraph)
    ag_graphs = build_bucket_graphs(agent_fused_subgraph)

    def run_bucketed_step(graphs, eager_fn, o_in, res_in):
        t_val = o_in.shape[0]
        b = pick_bucket(t_val)
        if b is None:
            return eager_fn(o_in, res_in)
        g, static_o, static_r, static_out = graphs[b]
        static_o[:t_val].copy_(o_in)
        static_r[:t_val].copy_(res_in)
        g.replay()
        return static_out[:t_val]

    rows = []
    regime_stats = {}

    print(
        "\n=== Fused Subgraph Comparison Across Realistic Serving Regimes (Ascend 910B2C, W8A8) ===",
        flush=True,
    )
    hdr = (
        f"{'Regime':<24} | {'T':>4} | {'Bkt':>4} | {'RelErr':>8} | "
        f"{'OffEag(us)':>10} | {'OffGrp(us)':>10} | {'AgEag(us)':>9} | {'AgGrp(us)':>9} | "
        f"{'AgE/OffE':>8} | {'AgG/OffG':>8}"
    )
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)

    for reg_name, t_list in REGIMES:
        reg_rows = []
        for t_val in t_list:
            o_in = (torch.randn(t_val, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
            res_in = (torch.randn(t_val, H, dtype=torch.float32, device=device) * 0.2).to(dtype)

            # End-to-end subgraph numerical check
            ref_out = official_fused_subgraph(o_in, res_in)
            ag_out = agent_fused_subgraph(o_in, res_in)
            rel_err = (torch.norm(ref_out.float() - ag_out.float()) / (torch.norm(ref_out.float()) + 1e-6)).item()

            t_off_eag = time_eager(lambda: official_fused_subgraph(o_in, res_in))
            t_off_grp = time_eager(lambda: run_bucketed_step(off_graphs, official_fused_subgraph, o_in, res_in))
            t_ag_eag = time_eager(lambda: agent_fused_subgraph(o_in, res_in))
            t_ag_grp = time_eager(lambda: run_bucketed_step(ag_graphs, agent_fused_subgraph, o_in, res_in))

            b = pick_bucket(t_val)
            b_str = str(b) if b is not None else "Eag"
            sp_eag = t_off_eag / t_ag_eag
            sp_grp = t_off_grp / t_ag_grp

            print(
                f"{reg_name:<24} | {t_val:>4d} | {b_str:>4} | {rel_err:>8.2e} | "
                f"{t_off_eag:>10.2f} | {t_off_grp:>10.2f} | {t_ag_eag:>9.2f} | {t_ag_grp:>9.2f} | "
                f"{sp_eag:>7.2f}x | {sp_grp:>7.2f}x",
                flush=True,
            )
            r = {
                "regime": reg_name,
                "T": t_val,
                "bucket": b,
                "rel_err": rel_err,
                "off_eager_us": t_off_eag,
                "off_graph_us": t_off_grp,
                "agent_eager_us": t_ag_eag,
                "agent_graph_us": t_ag_grp,
                "speedup_eager": sp_eag,
                "speedup_graph": sp_grp,
            }
            rows.append(r)
            reg_rows.append(r)

        avg_oe = sum(x["off_eager_us"] for x in reg_rows) / len(reg_rows)
        avg_og = sum(x["off_graph_us"] for x in reg_rows) / len(reg_rows)
        avg_ae = sum(x["agent_eager_us"] for x in reg_rows) / len(reg_rows)
        avg_ag = sum(x["agent_graph_us"] for x in reg_rows) / len(reg_rows)
        regime_stats[reg_name] = {
            "avg_off_eager_us": avg_oe,
            "avg_off_graph_us": avg_og,
            "avg_agent_eager_us": avg_ae,
            "avg_agent_graph_us": avg_ag,
            "avg_speedup_eager": avg_oe / avg_ae,
            "avg_speedup_graph": avg_og / avg_ag,
        }

    print("\n=== Per-Regime Average Summary ===", flush=True)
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
        json.dumps(
            {
                "use_dequant_swiglu_quant": use_dequant_swiglu_quant,
                "buckets": GRAPH_BUCKETS,
                "rows": rows,
                "regime_summary": regime_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved JSON to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

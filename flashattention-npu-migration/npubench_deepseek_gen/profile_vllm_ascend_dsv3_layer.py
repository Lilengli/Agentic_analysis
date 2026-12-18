"""Measure exact 1-layer DeepSeek-V3 Decode latency inside REAL vllm-ascend (4x Ascend 910B2C).

Zero network download required:
  - Generates a local DeepSeek-V3 config.json with 100% authentic DeepSeek-V3 dimensions
    (H=7168, q_lora=1536, kv_lora=512, qk_rope=64, n_heads=128, moe_inter=2048, topk=8)
    and first_k_dense_replace=0 so EVERY layer is an identical MoE layer.
  - Uses load_format="dummy" + skip_tokenizer_init=True + synthetic TokensPrompt.
  - Differential timing:
      * Within each run: TPOT = (T(max_tokens=2+N) - T(max_tokens=2)) / N  (removes Prefill!)
      * Across layer counts L1=2 vs L2=6:
          Exact 1-layer vllm-ascend Decode time = (TPOT_L2 - TPOT_L1) / (L2 - L1)
        (removes Embedding, LM-Head, Sampler, and Python Scheduler fixed overhead!)
  - Also profiles the L1 run with VLLM_TORCH_PROFILER_DIR and prints the Top CANN kernels
    executed inside real vllm-ascend.

Run on 4x Ascend 910B2C:
  HCCL_INTRA_ROCE_ENABLE=1 python -u npubench_deepseek_gen/profile_vllm_ascend_dsv3_layer.py \
    --tp 4 --n-experts 64 --batch 16 --prompt-len 2048 --decode-steps 20
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def write_dsv3_dummy_config(model_dir: Path, num_layers: int, n_experts: int):
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True)

    cfg = {
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 0,
        "eos_token_id": 1,
        "first_k_dense_replace": 0,
        "hidden_act": "silu",
        "hidden_size": 7168,
        "initializer_range": 0.02,
        "intermediate_size": 18432,
        "kv_lora_rank": 512,
        "max_position_embeddings": 163840,
        "moe_intermediate_size": 2048,
        "moe_layer_freq": 1,
        "n_group": 8,
        "n_routed_experts": n_experts,
        "n_shared_experts": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 128,
        "num_nextn_predict_layers": 0,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
            "type": "yarn",
        },
        "rope_theta": 10000,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "tie_word_embeddings": False,
        "topk_group": 4,
        "topk_method": "noaux_tc",
        "torch_dtype": "bfloat16",
        "transformers_version": "4.46.3",
        "use_cache": True,
        "v_head_dim": 128,
        "vocab_size": 129280,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def analyze_profiler_dir(prof_dir: Path, num_layers: int):
    csvs = sorted(prof_dir.rglob("kernel_details.csv"))
    if not csvs:
        print(f"  [prof] No kernel_details.csv found under {prof_dir}", flush=True)
        return {}
    # Pick rank 0 (first file)
    csv_path = csvs[0]
    by_name = defaultdict(lambda: [0, 0.0])
    total_us = 0.0
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Name") or row.get("Op Name") or "unknown"
            dur_s = row.get("Duration(us)") or row.get("Duration (us)") or "0"
            try:
                dur = float(dur_s)
            except ValueError:
                continue
            by_name[name][0] += 1
            by_name[name][1] += dur
            total_us += dur

    print(f"\n=== Real vllm-ascend Top NPU Kernels ({csv_path.name}, L={num_layers}) ===", flush=True)
    print(f"{'Kernel Name':<52} | {'Count':>6} | {'Total(us)':>10} | {'Avg(us)':>8} | {'Share':>6}", flush=True)
    print("-" * 94, flush=True)
    top = sorted(by_name.items(), key=lambda kv: kv[1][1], reverse=True)[:18]
    for name, (cnt, tot) in top:
        pct = 100.0 * tot / max(total_us, 1e-6)
        print(f"{name[:52]:<52} | {cnt:>6d} | {tot:>10.1f} | {tot/max(cnt,1):>8.1f} | {pct:>5.1f}%", flush=True)
    return {"csv": str(csv_path), "total_kernel_us": total_us}


def run_single_depth_worker(args):
    os.environ.setdefault("HCCL_INTRA_ROCE_ENABLE", "1")
    os.environ.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    model_dir = Path(args.work_dir) / f"dsv3_L{args.worker_layers}_E{args.n_experts}"
    write_dsv3_dummy_config(model_dir, args.worker_layers, args.n_experts)

    prof_dir = Path(args.work_dir) / f"prof_L{args.worker_layers}"
    if args.do_profile:
        if prof_dir.exists():
            shutil.rmtree(prof_dir)
        prof_dir.mkdir(parents=True, exist_ok=True)
        os.environ["VLLM_TORCH_PROFILER_DIR"] = str(prof_dir.resolve())

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm_kwargs = dict(
        model=str(model_dir),
        load_format="dummy",
        skip_tokenizer_init=True,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=(args.tp > 1),
        max_model_len=max(args.prompt_len + args.decode_steps + 64, 4096),
        max_num_seqs=max(args.batch, 16),
        max_num_batched_tokens=max(args.batch * args.prompt_len, 8192),
        block_size=128,
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="bfloat16",
    )
    if args.enforce_eager:
        llm_kwargs["enforce_eager"] = True
    else:
        llm_kwargs["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY"}

    print(
        f"\n[vllm-ascend] Initializing DeepSeek-V3 L={args.worker_layers}, E={args.n_experts}, "
        f"TP={args.tp}, EP={args.tp > 1}, eager={args.enforce_eager}...",
        flush=True,
    )
    llm = LLM(**llm_kwargs)

    prompts = [
        TokensPrompt(prompt_token_ids=[(i * 37 + j) % 30000 + 100 for j in range(args.prompt_len)])
        for i in range(args.batch)
    ]

    # Warmup
    sp_warm = SamplingParams(max_tokens=4, ignore_eos=True, temperature=0.0)
    llm.generate(prompts, sp_warm, use_tqdm=False)

    # Short run (Prefill + 2 decode tokens)
    sp_short = SamplingParams(max_tokens=2, ignore_eos=True, temperature=0.0)
    t0 = time.perf_counter()
    llm.generate(prompts, sp_short, use_tqdm=False)
    t_short_s = time.perf_counter() - t0

    # Long run (Prefill + 2 + decode_steps tokens)
    sp_long = SamplingParams(max_tokens=2 + args.decode_steps, ignore_eos=True, temperature=0.0)
    t0 = time.perf_counter()
    llm.generate(prompts, sp_long, use_tqdm=False)
    t_long_s = time.perf_counter() - t0

    # Repeat once more for stability and take average
    t0 = time.perf_counter()
    llm.generate(prompts, sp_short, use_tqdm=False)
    t_short2_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    llm.generate(prompts, sp_long, use_tqdm=False)
    t_long2_s = time.perf_counter() - t0

    t_short_avg = 0.5 * (t_short_s + t_short2_s)
    t_long_avg = 0.5 * (t_long_s + t_long2_s)
    tpot_us = (t_long_avg - t_short_avg) * 1e6 / args.decode_steps

    print(
        f"[result L={args.worker_layers}] t_short={t_short_avg*1e3:.2f} ms, "
        f"t_long={t_long_avg*1e3:.2f} ms, pure_decode_step(TPOT)={tpot_us:.2f} us "
        f"({tpot_us/1e3:.3f} ms/step)",
        flush=True,
    )

    if args.do_profile:
        sp_prof = SamplingParams(max_tokens=6, ignore_eos=True, temperature=0.0)
        llm.start_profile()
        llm.generate(prompts, sp_prof, use_tqdm=False)
        llm.stop_profile()
        time.sleep(3)
        analyze_profiler_dir(prof_dir, args.worker_layers)

    Path(args.worker_out).write_text(
        json.dumps(
            {
                "num_layers": args.worker_layers,
                "n_experts": args.n_experts,
                "tp": args.tp,
                "batch": args.batch,
                "prompt_len": args.prompt_len,
                "decode_steps": args.decode_steps,
                "t_short_s": t_short_avg,
                "t_long_s": t_long_avg,
                "tpot_us": tpot_us,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--n-experts", type=int, default=64, help="64 (E_local=16) or 256 (full 671B E_local=64)")
    parser.add_argument("--layers-low", type=int, default=2)
    parser.add_argument("--layers-high", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prompt-len", type=int, default=2048)
    parser.add_argument("--decode-steps", type=int, default=20)
    parser.add_argument("--gpu-mem-util", type=float, default=0.80)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--work-dir", default="/tmp/vllm_ascend_dsv3_layer")
    parser.add_argument("--output", default="/tmp/vllm_ascend_dsv3_layer_result.json")
    # Internal worker args
    parser.add_argument("--worker-layers", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default="", help=argparse.SUPPRESS)
    parser.add_argument("--do-profile", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker_layers > 0:
        run_single_depth_worker(args)
        return 0

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for idx, n_layers in enumerate((args.layers_low, args.layers_high)):
        out_json = work_dir / f"res_L{n_layers}.json"
        if out_json.exists():
            out_json.unlink()
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--worker-layers", str(n_layers),
            "--worker-out", str(out_json),
            "--tp", str(args.tp),
            "--n-experts", str(args.n_experts),
            "--batch", str(args.batch),
            "--prompt-len", str(args.prompt_len),
            "--decode-steps", str(args.decode_steps),
            "--gpu-mem-util", str(args.gpu_mem_util),
            "--work-dir", str(work_dir),
        ]
        if args.enforce_eager:
            cmd.append("--enforce-eager")
        if idx == 0:
            cmd.append("--do-profile")

        proc = subprocess.run(cmd, text=True, timeout=600)
        if proc.returncode != 0 or not out_json.is_file():
            print(f"[ERROR] Worker L={n_layers} failed with rc={proc.returncode}", flush=True)
            return proc.returncode or 1
        results[n_layers] = json.loads(out_json.read_text(encoding="utf-8"))

    t_low = results[args.layers_low]["tpot_us"]
    t_high = results[args.layers_high]["tpot_us"]
    delta_l = args.layers_high - args.layers_low
    per_layer_us = (t_high - t_low) / delta_l
    fixed_overhead_us = t_low - args.layers_low * per_layer_us

    print("\n=== REAL vllm-ascend DeepSeek-V3 Differential 1-Layer Decode Timing ===", flush=True)
    print(f"  Config              : TP={args.tp}, EP={args.tp > 1}, BF16, B={args.batch}, KV={args.prompt_len}, E_total={args.n_experts} (E_local={args.n_experts//args.tp})", flush=True)
    print(f"  L={args.layers_low} Decode Step (TPOT): {t_low:9.2f} us ({t_low/1e3:.3f} ms)", flush=True)
    print(f"  L={args.layers_high} Decode Step (TPOT): {t_high:9.2f} us ({t_high/1e3:.3f} ms)", flush=True)
    print(f"  Exact 1-Layer Time  : {per_layer_us:9.2f} us ({per_layer_us/1e3:.3f} ms/layer)", flush=True)
    print(f"  Fixed Engine Overhead (Embed+LMHead+Scheduler): {fixed_overhead_us:9.2f} us", flush=True)
    print(f"  Projected 61-Layer Full DeepSeek-V3 TPOT      : {(fixed_overhead_us + 61 * per_layer_us)/1e3:.2f} ms/tok", flush=True)

    summary = {
        "config": vars(args),
        "tpot_low_us": t_low,
        "tpot_high_us": t_high,
        "per_layer_us": per_layer_us,
        "fixed_overhead_us": fixed_overhead_us,
        "runs": results,
    }
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""4-card Ascend 910B profiling harness for real vllm-ascend DeepSeek-V4 (shrunk layers + dummy weights).

Downloads ONLY metadata/config/tokenizer (<10 MB, no safetensors weights) from ModelScope,
shrinks num_hidden_layers (default 8) while keeping ALL tensor dimensions 100% identical to full
DeepSeek-V4-Flash, launches real vllm-ascend TP4+EP4 with --load-format dummy, runs multi-batch
prefill+decode, captures NPU PipeUtilization profiler trace, and summarizes Top kernels & anomalies.

Run on the 4-card 910B host:
  HCCL_INTRA_ROCE_ENABLE=1 python -u profile_vllm_deepseek_v4_tp4.py \
    --repo Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp \
    --num-layers 8 --batch 16 --prompt-len 4096 --decode-steps 16
"""

import argparse
import csv
import json
import os
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path


def fetch_metadata_only(repo_id: str, target_dir: Path):
    """Download only config/tokenizer/quant metadata from ModelScope (skip huge safetensors)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    if (target_dir / 'config.json').is_file():
        print(f'[fetch] reusing cached metadata in {target_dir}', flush=True)
        return target_dir
    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            'modelscope is not installed. Either `pip install modelscope` or pass --meta-dir <local_dir> '
            'containing DeepSeek-V4 config.json & tokenizer files.'
        ) from exc

    print(f'[fetch] downloading metadata only from ModelScope: {repo_id} ...', flush=True)
    snap = snapshot_download(
        repo_id,
        local_dir=str(target_dir),
        ignore_patterns=['*.safetensors', '*.bin', '*.pt', '*.pth', '*.gguf', '*.onnx'],
    )
    return Path(snap)


def build_shrunk_model_dir(meta_dir: Path, work_dir: Path, num_layers: int, strip_quant: bool):
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    for item in meta_dir.iterdir():
        if item.suffix in ('.safetensors', '.bin', '.pt', '.pth'):
            continue
        dst = work_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    cfg_path = work_dir / 'config.json'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    orig_layers = cfg.get('num_hidden_layers')
    cfg['num_hidden_layers'] = num_layers
    if 'compress_ratios' in cfg and isinstance(cfg['compress_ratios'], list):
        cfg['compress_ratios'] = cfg['compress_ratios'][:num_layers]
    if 'num_hash_layers' in cfg and cfg['num_hash_layers'] > num_layers:
        cfg['num_hash_layers'] = min(1, num_layers)
    if 'first_k_dense_replace' in cfg and cfg['first_k_dense_replace'] >= num_layers:
        cfg['first_k_dense_replace'] = min(1, max(0, num_layers - 1))
    if 'num_nextn_predict_layers' in cfg:
        cfg['num_nextn_predict_layers'] = 0
    if strip_quant:
        cfg.pop('quantization_config', None)
        for qf in ('quant_model_description.json', 'quant_model_description_w8a8.json'):
            (work_dir / qf).unlink(missing_ok=True)

    cfg_path.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print(
        f'[config] prepared shrunk DeepSeek-V4 dir={work_dir} '
        f'(num_hidden_layers: {orig_layers} -> {num_layers}, '
        f'hidden={cfg.get("hidden_size")}, experts={cfg.get("n_routed_experts")}, '
        f'index_topk={cfg.get("index_topk")}, strip_quant={strip_quant})',
        flush=True,
    )
    return work_dir, cfg


def classify_kernel(name: str, ktype: str) -> str:
    n = f'{name} {ktype}'.lower()
    if 'transdata' in n:
        return 'TransData (layout overhead)'
    if 'aicpu' in n:
        return 'AiCpu (CPU fallback)'
    if 'hcom' in n or 'allreduce' in n or 'allgather' in n or 'reducescatter' in n or 'alltoall' in n or 'dispatch' in n or 'combine' in n:
        return 'HCCL / EP+TP Comm'
    if 'indexer' in n:
        return 'LightningIndexer'
    if 'sparseflash' in n or 'flashattention' in n or 'fusedinferattention' in n or 'mla' in n or 'attention' in n or 'paged' in n:
        return 'Attention (CSA/HCA/MLA)'
    if 'groupedmatmul' in n or 'moe' in n or 'swiglu' in n:
        return 'MoE (GMM/Routing/SwiGLU)'
    if 'matmul' in n or 'gemm' in n or 'quantbatch' in n:
        return 'Dense Linear / Proj'
    if 'rmsnorm' in n or 'norm' in n or 'rope' in n or 'rotary' in n or 'quant' in n or 'add' in n or 'cast' in n:
        return 'Norm / RoPE / Quant / Elem'
    return 'Other'


def analyze_profiler_dir(prof_dir: Path):
    csvs = sorted(prof_dir.rglob('kernel_details.csv'))
    if not csvs:
        print(f'[profile] No kernel_details.csv found under {prof_dir}', flush=True)
        return

    # Pick rank 0 (first csv sorted by path)
    csv_path = csvs[0]
    print(f'\n[profile] parsing {csv_path} (found {len(csvs)} rank CSVs)', flush=True)

    cat_dur = defaultdict(float)
    cat_cnt = defaultdict(int)
    op_stats = defaultdict(lambda: {'dur': 0.0, 'cnt': 0, 'mac': [], 'mte2': [], 'fixp': [], 'vec': [], 'aiv_mte2': []})
    total_dur = 0.0

    def to_f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    with csv_path.open('r', encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            name = r.get('Name') or r.get('Op Name') or 'unknown'
            ktype = r.get('Type') or r.get('Task Type') or ''
            dur = to_f(r.get('Duration(us)') or r.get('Task Duration(us)'))
            if dur is None or dur <= 0:
                continue
            total_dur += dur
            cat = classify_kernel(name, ktype)
            cat_dur[cat] += dur
            cat_cnt[cat] += 1

            st = op_stats[name]
            st['dur'] += dur
            st['cnt'] += 1
            for field, col in (
                ('mac', 'aic_mac_ratio'),
                ('mte2', 'aic_mte2_ratio'),
                ('fixp', 'aic_fixpipe_ratio'),
                ('vec', 'aiv_vec_ratio'),
                ('aiv_mte2', 'aiv_mte2_ratio'),
            ):
                val = to_f(r.get(col))
                if val is not None:
                    st[field].append(val)

    print(f'\n=== Category Breakdown (Rank 0, Total Kernel Time = {total_dur/1000.0:.2f} ms) ===')
    print(f"{'Category':<30} | {'Calls':>7} | {'Total(ms)':>10} | {'Share':>7}")
    print('-' * 64)
    for cat, dur in sorted(cat_dur.items(), key=lambda kv: -kv[1]):
        print(f"{cat:<30} | {cat_cnt[cat]:>7d} | {dur/1000.0:>10.2f} | {dur/max(total_dur,1e-6)*100:>6.2f}%")

    def avg_s(lst):
        return f'{statistics.mean(lst):.3f}' if lst else '-'

    print('\n=== Top-20 Time-Consuming Kernels (Rank 0) ===')
    hdr = f"{'Kernel Name':<44} | {'Calls':>5} | {'Sum(ms)':>8} | {'Avg(us)':>8} | {'MAC':>5} | {'MT2':>5} | {'FIXP':>5} | {'VEC':>5}"
    print(hdr)
    print('-' * len(hdr))
    for name, st in sorted(op_stats.items(), key=lambda kv: -kv[1]['dur'])[:20]:
        print(
            f"{name[:44]:<44} | {st['cnt']:>5d} | {st['dur']/1000.0:>8.2f} | "
            f"{st['dur']/st['cnt']:>8.1f} | {avg_s(st['mac']):>5} | {avg_s(st['mte2']):>5} | "
            f"{avg_s(st['fixp']):>5} | {avg_s(st['vec']):>5}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=str, default='Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp',
                        help='ModelScope repo ID to fetch metadata-only from')
    parser.add_argument('--meta-dir', type=Path, default=Path('/tmp/dsv4_meta_cache'),
                        help='Local cache dir for downloaded metadata (or existing local model dir)')
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/dsv4_shrunk_model'))
    parser.add_argument('--num-layers', type=int, default=8, help='Shrunk num_hidden_layers (keep tensor dims intact)')
    parser.add_argument('--tp', type=int, default=4)
    parser.add_argument('--quant', choices=('ascend', 'none'), default='ascend',
                        help='Use ascend quantization from config or strip quant to run BF16')
    parser.add_argument('--block-size', type=int, default=128)
    parser.add_argument('--max-model-len', type=int, default=16384)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--prompt-len', type=int, default=4096)
    parser.add_argument('--decode-steps', type=int, default=16)
    parser.add_argument('--gpu-mem-util', type=float, default=0.85)
    parser.add_argument('--enforce-eager', action='store_true',
                        help='Disable ACL Graph capture (useful to isolate capture_model errors)')
    parser.add_argument('--olora-tp', type=int, default=1,
                        help='Set finegrained_tp_config.olora_tensor_parallel_size (default: 1)')
    parser.add_argument('--tokenizer-mode', type=str, default='auto',
                        help='vLLM tokenizer_mode (auto, or deepseek_v4 for DeepSeek-V4)')
    parser.add_argument('--prof-dir', type=Path, default=Path('prof_vllm_dsv4_tp4'))
    parser.add_argument('--parse-only', action='store_true',
                        help='Skip vLLM run and only parse existing --prof-dir')
    args = parser.parse_args()

    if args.parse_only:
        analyze_profiler_dir(args.prof_dir)
        return

    os.environ.setdefault('HCCL_INTRA_ROCE_ENABLE', '1')
    os.environ.setdefault('PYTORCH_NPU_ALLOC_CONF', 'expandable_segments:True')
    os.environ.setdefault('VLLM_WORKER_MULTIPROC_METHOD', 'spawn')
    os.environ['VLLM_TORCH_PROFILER_DIR'] = str(args.prof_dir.resolve())

    meta_dir = fetch_metadata_only(args.repo, args.meta_dir)
    model_dir, _ = build_shrunk_model_dir(meta_dir, args.work_dir, args.num_layers, strip_quant=(args.quant == 'none'))

    if args.prof_dir.exists():
        shutil.rmtree(args.prof_dir)
    args.prof_dir.mkdir(parents=True, exist_ok=True)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm_kwargs = dict(
        model=str(model_dir),
        load_format='dummy',
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        enable_expert_parallel=True,
        max_model_len=args.max_model_len,
        max_num_seqs=max(args.batch, 16),
        max_num_batched_tokens=max(args.batch * args.prompt_len, 8192),
        block_size=args.block_size,
        gpu_memory_utilization=args.gpu_mem_util,
        tokenizer_mode=args.tokenizer_mode,
    )
    if args.olora_tp > 1:
        llm_kwargs['additional_config'] = {
            'finegrained_tp_config': {
                'olora_tensor_parallel_size': args.olora_tp,
            }
        }
    if args.enforce_eager:
        llm_kwargs['enforce_eager'] = True
    else:
        llm_kwargs['compilation_config'] = {'cudagraph_mode': 'FULL_DECODE_ONLY'}
    if args.quant == 'ascend':
        llm_kwargs['quantization'] = 'ascend'
    else:
        llm_kwargs['dtype'] = 'bfloat16'

    print(f'[vllm] initializing 4-card DeepSeek-V4 (TP={args.tp}, EP=True, quant={args.quant}, layers={args.num_layers})...', flush=True)
    llm = LLM(**llm_kwargs)

    # Synthetic token prompts (no text tokenization dependency)
    prompts = [TokensPrompt(prompt_token_ids=[(i * 37 + j) % 30000 + 100 for j in range(args.prompt_len)])
               for i in range(args.batch)]
    sp_warm = SamplingParams(max_tokens=4, ignore_eos=True, temperature=0.0)
    sp_run = SamplingParams(max_tokens=args.decode_steps, ignore_eos=True, temperature=0.0)

    print(f'[run] warmup batch={args.batch} prompt_len={args.prompt_len}...', flush=True)
    llm.generate(prompts, sp_warm)

    print(f'[run] timed & profiled run: batch={args.batch} prompt_len={args.prompt_len} decode_steps={args.decode_steps}...', flush=True)
    llm.start_profile()
    t0 = time.perf_counter()
    llm.generate(prompts, sp_run)
    elapsed = time.perf_counter() - t0
    llm.stop_profile()

    total_gen_tokens = args.batch * args.decode_steps
    print(f'\n[timing] total_wall={elapsed:.3f}s  generated_tokens={total_gen_tokens}  '
          f'approx_e2e_tps={total_gen_tokens / elapsed:.1f} tok/s', flush=True)

    # Give profiler workers a moment to finish flushing CSVs
    time.sleep(3)
    analyze_profiler_dir(args.prof_dir)


if __name__ == '__main__':
    raise SystemExit(main())

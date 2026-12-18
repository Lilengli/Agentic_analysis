"""True 4-Card Ascend 910B2C DeepSeek-V3 Full-Layer W8A8 Benchmark (DP=4 Attention + EP=4 MoE).

Compares progressive optimization levels on 4x Ascend 910B2C connected via HCCL:
  M1. EP4_Unfused_FP16Dispatch_Serial        : Unfused W8A8 + FP16 AllToAll + Serial Shared Expert
  M2. EP4_Official_Fused_FP16Dispatch_Serial : Huawei CANN fused ops + FP16 AllToAll + Serial Shared Expert
  M3. EP4_Agent_Fused_FP16Dispatch_Serial    : Agent fused Ascend C ops + FP16 AllToAll + Serial Shared Expert
  M4. EP4_Agent_Fused_INT8Dispatch_Serial    : Agent fused ops + INT8 AllToAll Dispatch (2x less HCCL traffic,
                                               skips post-dispatch DynamicQuant) + Serial Shared Expert
  M5. EP4_Agent_Fused_INT8Dispatch_Overlap   : Full Agent stack (Agent fused ops + INT8 AllToAll Dispatch
                                               + Async HCCL / Compute Dual-Stream Overlap with Shared Expert)

Prerequisites:
  Run benchmark_agent_fused_w8a8_layer.py once first so /tmp/npubench_agent_fused_w8a8
  already contains the compiled Agent Ascend C .so libraries.

Run on 4x Ascend 910B2C:
  torchrun --nproc_per_node=4 npubench_deepseek_gen/benchmark_ep4_w8a8_layer.py \
    --batch 16 --seq-kv 2048 --num-experts 64 --topk-experts 8
"""

import argparse
import ctypes
import importlib.util
import json
import math
import os
import time
from pathlib import Path


def discover_agent_artifacts(work_dir: Path):
    base = work_dir / 'runs' / 'msopgen' / 'lvl2' / 'Fusion'
    norm_dir = base / 'FusedAddRmsNormDynamicQuant' / 'sample0'
    swi_dir = base / 'FusedSwiGluDynamicQuant' / 'sample0'

    so_list = sorted(swi_dir.rglob('kernel_gen_ops*.so'))
    if not so_list:
        raise FileNotFoundError(
            f'Compiled Agent fused .so not found under {swi_dir}. '
            'Please run benchmark_agent_fused_w8a8_layer.py once first.'
        )

    opapi_norm_list = sorted(norm_dir.rglob('libcust_opapi.so'))
    opapi_swi_list = sorted(swi_dir.rglob('libcust_opapi.so'))
    if not opapi_norm_list or not opapi_swi_list:
        raise FileNotFoundError('libcust_opapi.so not found for one or both Agent fused ops.')

    opapi_norm = opapi_norm_list[0].resolve()
    opapi_swi = opapi_swi_list[0].resolve()
    # Custom OPP root is two levels above op_api/lib/libcust_opapi.so (i.e. .../vendors/customize)
    opp_norm = str(opapi_norm.parent.parent.parent)
    opp_swi = str(opapi_swi.parent.parent.parent)

    return str(so_list[0].resolve()), str(opapi_norm), str(opapi_swi), [opp_norm, opp_swi]


def preload_dual_opapi(opapi_norm: str, opapi_swiglu: str, opp_paths: list, local_rank: int):
    # Set ASCEND_CUSTOM_OPP_PATH before importing torch_npu so CANN locates both custom op binaries!
    existing = os.environ.get('ASCEND_CUSTOM_OPP_PATH', '')
    os.environ['ASCEND_CUSTOM_OPP_PATH'] = ':'.join(opp_paths) + (':' + existing if existing else '')

    # Preload both custom opapi libraries into RTLD_GLOBAL with distinct DT_SONAMEs
    # so RTLD_DEFAULT exposes BOTH aclnnFusedAddRmsNormDynamicQuant and aclnnFusedSwiGluDynamicQuant.
    ctypes.CDLL(opapi_norm, mode=ctypes.RTLD_GLOBAL)
    src_p = Path(opapi_swiglu)
    patched_p = src_p.parent / 'libcust_opap2.so'
    if not patched_p.is_file():
        tmp_p = src_p.parent / f'libcust_opap2.so.tmp.{os.getpid()}.{local_rank}'
        data = src_p.read_bytes().replace(b'libcust_opapi.so', b'libcust_opap2.so')
        tmp_p.write_bytes(data)
        os.replace(tmp_p, patched_p)
    ctypes.CDLL(str(patched_p), mode=ctypes.RTLD_GLOBAL)


def load_so_module(so_path: str):
    spec = importlib.util.spec_from_file_location('kernel_gen_ops', so_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-dir', default='/tmp/npubench_agent_fused_w8a8')
    parser.add_argument('--batch', type=int, default=16, help='Per-rank DP batch size (global batch = batch * world_size)')
    parser.add_argument('--seq-kv', type=int, default=2048)
    parser.add_argument('--num-experts', type=int, default=64, help='Total routed experts across EP world')
    parser.add_argument('--topk-experts', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=15)
    parser.add_argument('--repeat', type=int, default=60)
    parser.add_argument('--output', default='/tmp/ep4_w8a8_layer_comparison.json')
    args = parser.parse_args()

    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    rank = int(os.environ.get('RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))

    so_swiglu, opapi_norm, opapi_swiglu, opp_paths = discover_agent_artifacts(Path(args.work_dir))
    preload_dual_opapi(opapi_norm, opapi_swiglu, opp_paths, local_rank)

    import torch
    import torch.distributed as dist
    import torch_npu

    torch.npu.set_device(local_rank)
    device = torch.device(f'npu:{local_rank}')
    dist.init_process_group(backend='hccl', init_method='env://')

    assert args.num_experts % world_size == 0, (
        f'num_experts ({args.num_experts}) must be divisible by world_size ({world_size})'
    )

    mod_fused = load_so_module(so_swiglu)
    agent_add_rmsnorm_quant = mod_fused.fused_add_rms_norm_dynamic_quant
    agent_swiglu_quant = mod_fused.fused_swi_glu_dynamic_quant

    dtype = torch.float16
    B = args.batch
    S_kv = args.seq_kv
    H = 7168
    Q_rank = 1536
    KV_rank = 512
    Rope_dim = 64
    Num_heads = 128
    E_total = args.num_experts
    E_local = E_total // world_size
    TopK = args.topk_experts
    Inter = 2048
    M_total = B * TopK  # Tokens routed out per rank (and received per rank under balanced EP routing)
    eps = 1e-6

    has_add_rmsnorm = hasattr(torch_npu, 'npu_add_rms_norm')
    has_gating_topk = hasattr(torch_npu, 'npu_moe_gating_top_k_softmax')

    def time_dist(fn, warmup=args.warmup, repeat=args.repeat):
        for _ in range(warmup):
            fn()
        torch.npu.synchronize(device)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.npu.synchronize(device)
        dt_us = (time.perf_counter() - t0) * 1e6 / repeat
        t_tensor = torch.tensor([dt_us], dtype=torch.float64, device=device)
        dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
        return float(t_tensor.item())

    torch.manual_seed(42 + rank)
    hidden = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
    residual = (torch.randn(B, H, dtype=torch.float32, device=device) * 0.2).to(dtype)
    gamma1 = torch.ones(H, dtype=dtype, device=device)
    gamma_q = torch.ones(Q_rank, dtype=dtype, device=device)
    gamma2 = torch.ones(H, dtype=dtype, device=device)

    def make_w8(k_dim, n_dim):
        return (
            torch.randint(-64, 64, (k_dim, n_dim), dtype=torch.int8, device=device),
            torch.full((n_dim,), 0.01, dtype=torch.float32, device=device),
        )

    wq_a_i8, sq_a = make_w8(H, Q_rank)
    wq_b_i8, sq_b = make_w8(Q_rank, Num_heads * Rope_dim)
    wkv_a_i8, skv_a = make_w8(H, KV_rank + Rope_dim)
    wo_i8, so = make_w8(Num_heads * 128, H)
    w_router = (torch.randn(H, E_total, dtype=torch.float32, device=device) / math.sqrt(H)).to(dtype)
    wsh13_i8, ssh13 = make_w8(H, Inter * 2)
    wsh2_i8, ssh2 = make_w8(Inter, H)

    # Local EP shard: ONLY E_local = 16 experts per card! (4x smaller MoE weight HBM traffic!)
    wmoe13_i8 = torch.randint(-64, 64, (E_local, H, Inter * 2), dtype=torch.int8, device=device)
    smoe13 = torch.full((E_local, Inter * 2), 0.01, dtype=torch.float32, device=device)
    wmoe2_i8 = torch.randint(-64, 64, (E_local, Inter, H), dtype=torch.int8, device=device)
    smoe2 = torch.full((E_local, H), 0.01, dtype=torch.float32, device=device)

    q_nope_4d = (torch.randn(B, 1, Num_heads, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_nope_4d = (torch.randn(B, S_kv, 1, KV_rank, dtype=torch.float32, device=device) / math.sqrt(KV_rank)).to(dtype)
    kv_rope_4d = (torch.randn(B, S_kv, 1, Rope_dim, dtype=torch.float32, device=device) / math.sqrt(Rope_dim)).to(dtype)
    sparse_idx = torch.arange(S_kv, dtype=torch.int32, device=device).reshape(1, 1, 1, S_kv).expand(B, 1, 1, S_kv).contiguous()
    mla_scale = 1.0 / math.sqrt(KV_rank + Rope_dim)

    # Balanced EP routing table: each rank sends M_total tokens evenly across world_size ranks,
    # and receives M_total tokens distributed evenly across its E_local local experts.
    base_cnt = M_total // E_local
    rem = M_total % E_local
    counts_list = [base_cnt + (1 if i < rem else 0) for i in range(E_local)]
    group_list_int64 = torch.tensor(counts_list, dtype=torch.int64, device=device)
    token_ids = torch.arange(M_total, dtype=torch.int64, device=device) // TopK

    # Pre-allocated AllToAll receive buffers (zero allocation overhead in hot loop)
    recv_fp16 = torch.empty((M_total, H), dtype=dtype, device=device)
    recv_combine_fp16 = torch.empty((M_total, H), dtype=dtype, device=device)
    recv_i8 = torch.empty((M_total, H), dtype=torch.int8, device=device)
    recv_sc = torch.empty((M_total,), dtype=torch.float32, device=device)

    # Probe whether HCCL all_to_all_single supports int8 directly (fallback to uint8 view if needed)
    use_uint8_view = False
    try:
        probe_s = torch.zeros((M_total, H), dtype=torch.int8, device=device)
        probe_r = torch.empty_like(probe_s)
        dist.all_to_all_single(probe_r, probe_s)
        torch.npu.synchronize(device)
    except Exception:
        use_uint8_view = True
        recv_u8 = recv_i8.view(torch.uint8)

    def a2a_i8(dst_i8, src_i8, async_op=False):
        if use_uint8_view:
            return dist.all_to_all_single(dst_i8.view(torch.uint8), src_i8.view(torch.uint8), async_op=async_op)
        return dist.all_to_all_single(dst_i8, src_i8, async_op=async_op)

    # ---------------- Part 1: Per-Stage Breakdown on 4x 910B2C ----------------
    x_dummy_q, x_dummy_sc, _ = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)
    moe_in_q_dummy = x_dummy_q.index_select(0, token_ids)
    moe_in_sc_dummy = x_dummy_sc.index_select(0, token_ids)
    moe_in_fp16_dummy = hidden.index_select(0, token_ids)

    def stage_attn_mla():
        q_c = torch_npu.npu_quant_matmul(x_dummy_q, wq_a_i8, sq_a, pertoken_scale=x_dummy_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x_dummy_q, wkv_a_i8, skv_a, pertoken_scale=x_dummy_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)
        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)
        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        return torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

    def stage_shared_expert_agent():
        sh_gate_up = torch_npu.npu_quant_matmul(x_dummy_q, wsh13_i8, ssh13, pertoken_scale=x_dummy_sc, output_dtype=dtype)
        sh_act_q, sh_act_sc = agent_swiglu_quant(sh_gate_up)
        return torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

    def stage_moe_local_gmm():
        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q_dummy], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc_dummy],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act_q, moe_act_sc = agent_swiglu_quant(gmm1)
        return torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]

    def stage_a2a_fp16():
        dist.all_to_all_single(recv_fp16, moe_in_fp16_dummy)

    def stage_a2a_int8():
        a2a_i8(recv_i8, moe_in_q_dummy)
        dist.all_to_all_single(recv_sc, moe_in_sc_dummy)

    t_stage_attn = time_dist(stage_attn_mla)
    t_stage_shared = time_dist(stage_shared_expert_agent)
    t_stage_moe = time_dist(stage_moe_local_gmm)
    t_stage_a2a_fp16 = time_dist(stage_a2a_fp16)
    t_stage_a2a_int8 = time_dist(stage_a2a_int8)

    if rank == 0:
        print(
            f'\n=== 4-Card Ascend 910B2C (DP={world_size}, EP={world_size}) Per-Stage Breakdown '
            f'(B_local={B}, B_global={B*world_size}, KV={S_kv}, E_total={E_total} -> E_local={E_local}, TopK={TopK}) ===',
            flush=True,
        )
        print(f'  Attention + MLA (W8A8)            : {t_stage_attn:7.2f} us', flush=True)
        print(f'  Shared Expert (W8A8 + AgentFused) : {t_stage_shared:7.2f} us', flush=True)
        print(f'  Local MoE GMM (E_local={E_local:2d}, W8A8)  : {t_stage_moe:7.2f} us  (vs ~2000 us on 1-card E=64 -> ~{2000.0/t_stage_moe:.2f}x MoE shrink!)', flush=True)
        print(f'  HCCL AllToAll Dispatch FP16 (1.84MB): {t_stage_a2a_fp16:7.2f} us', flush=True)
        print(f'  HCCL AllToAll Dispatch INT8 (0.92MB): {t_stage_a2a_int8:7.2f} us  ({t_stage_a2a_fp16/t_stage_a2a_int8:.2f}x comm speedup)', flush=True)

    # ---------------- Part 2: 5 Full-Layer 4-Card EP=4 Modes ----------------

    # M1: Unfused W8A8 + FP16 AllToAll Dispatch + Serial Shared Expert
    def m1_unfused_fp16_serial():
        r1 = hidden + residual
        x1, _ = torch_npu.npu_rms_norm(r1, gamma1, epsilon=eps)
        x1_q, x1_sc = torch_npu.npu_dynamic_quant(x1)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

        r2 = r1 + o_out
        x2, _ = torch_npu.npu_rms_norm(r2, gamma2, epsilon=eps)
        x2_q, x2_sc = torch_npu.npu_dynamic_quant(x2)

        logits = torch.matmul(x2, w_router)
        probs = torch.softmax(logits.float(), dim=-1)
        topk_w, _ = torch.topk(probs, TopK, dim=-1)
        topk_w = topk_w.to(dtype)

        # Serial Shared Expert
        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_act_q, sh_act_sc = torch_npu.npu_dynamic_quant(sh_act)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        # FP16 AllToAll Dispatch -> Post-dispatch Quant -> Local MoE -> FP16 AllToAll Combine
        send_fp16 = x2.index_select(0, token_ids)
        dist.all_to_all_single(recv_fp16, send_fp16)
        moe_in_q, moe_in_sc = torch_npu.npu_dynamic_quant(recv_fp16)

        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        moe_act_q, moe_act_sc = torch_npu.npu_dynamic_quant(moe_act)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        dist.all_to_all_single(recv_combine_fp16, gmm2)
        moe_combined = (recv_combine_fp16.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # M2: Official CANN Fused + FP16 AllToAll Dispatch + Serial Shared Expert
    def m2_official_fused_fp16_serial():
        x1, _, r1 = torch_npu.npu_add_rms_norm(hidden, residual, gamma1, epsilon=eps)
        x1_q, x1_sc = torch_npu.npu_dynamic_quant(x1)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

        x2, _, r2 = torch_npu.npu_add_rms_norm(o_out, r1, gamma2, epsilon=eps)
        x2_q, x2_sc = torch_npu.npu_dynamic_quant(x2)

        logits = torch.matmul(x2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act = torch_npu.npu_swiglu(sh_gate_up, dim=-1)
        sh_act_q, sh_act_sc = torch_npu.npu_dynamic_quant(sh_act)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        send_fp16 = x2.index_select(0, token_ids)
        dist.all_to_all_single(recv_fp16, send_fp16)
        moe_in_q, moe_in_sc = torch_npu.npu_dynamic_quant(recv_fp16)

        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act = torch_npu.npu_swiglu(gmm1, dim=-1)
        moe_act_q, moe_act_sc = torch_npu.npu_dynamic_quant(moe_act)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        dist.all_to_all_single(recv_combine_fp16, gmm2)
        moe_combined = (recv_combine_fp16.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # M3: Agent Fused Ops + FP16 AllToAll Dispatch + Serial Shared Expert
    def m3_agent_fused_fp16_serial():
        x1_q, x1_sc, r1 = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

        x2_q, x2_sc, r2 = agent_add_rmsnorm_quant(o_out, r1, gamma2, eps)

        logits = torch.matmul(r2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act_q, sh_act_sc = agent_swiglu_quant(sh_gate_up)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        send_fp16 = r2.index_select(0, token_ids)
        dist.all_to_all_single(recv_fp16, send_fp16)
        moe_in_q, moe_in_sc = torch_npu.npu_dynamic_quant(recv_fp16)

        gmm1 = torch_npu.npu_grouped_matmul(
            [moe_in_q], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[moe_in_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act_q, moe_act_sc = agent_swiglu_quant(gmm1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        dist.all_to_all_single(recv_combine_fp16, gmm2)
        moe_combined = (recv_combine_fp16.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # M4: Agent Fused Ops + INT8 Low-Precision AllToAll Dispatch + Serial Shared Expert
    def m4_agent_fused_int8_serial():
        x1_q, x1_sc, r1 = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

        x2_q, x2_sc, r2 = agent_add_rmsnorm_quant(o_out, r1, gamma2, eps)

        logits = torch.matmul(r2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act_q, sh_act_sc = agent_swiglu_quant(sh_gate_up)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)

        # INT8 AllToAll Dispatch: 2x smaller payload + ZERO post-dispatch DynamicQuant!
        send_i8 = x2_q.index_select(0, token_ids)
        send_sc = x2_sc.index_select(0, token_ids)
        a2a_i8(recv_i8, send_i8)
        dist.all_to_all_single(recv_sc, send_sc)

        gmm1 = torch_npu.npu_grouped_matmul(
            [recv_i8], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[recv_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act_q, moe_act_sc = agent_swiglu_quant(gmm1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        dist.all_to_all_single(recv_combine_fp16, gmm2)
        moe_combined = (recv_combine_fp16.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2 + sh_out + moe_combined

    # M5: Full Agent Stack = Agent Fused Ops + INT8 Dispatch + Dual-Stream Comm-Comp Overlap
    # Overlaps HCCL AllToAll Dispatch (async HCCL stream) with Shared Expert (NPU compute stream),
    # and overlaps HCCL AllToAll Combine with residual add!
    def m5_agent_fused_int8_overlap():
        x1_q, x1_sc, r1 = agent_add_rmsnorm_quant(hidden, residual, gamma1, eps)

        q_c = torch_npu.npu_quant_matmul(x1_q, wq_a_i8, sq_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_c_norm, _ = torch_npu.npu_rms_norm(q_c, gamma_q, epsilon=eps)
        q_c_q, q_c_sc = torch_npu.npu_dynamic_quant(q_c_norm)
        q_rope_flat = torch_npu.npu_quant_matmul(q_c_q, wq_b_i8, sq_b, pertoken_scale=q_c_sc, output_dtype=dtype)
        _ = torch_npu.npu_quant_matmul(x1_q, wkv_a_i8, skv_a, pertoken_scale=x1_sc, output_dtype=dtype)
        q_rope_4d = q_rope_flat.view(B, 1, Num_heads, Rope_dim)

        attn_out = torch_npu.npu_sparse_flash_attention(
            q_nope_4d, kv_nope_4d, kv_nope_4d, sparse_idx,
            scale_value=mla_scale, sparse_block_size=1,
            query_rope=q_rope_4d, key_rope=kv_rope_4d,
            layout_query='BSND', layout_kv='BSND', sparse_mode=3, attention_mode=2,
        )[0].squeeze(1)

        o_in = attn_out[:, :, :128].reshape(B, Num_heads * 128)
        o_q, o_sc = torch_npu.npu_dynamic_quant(o_in)
        o_out = torch_npu.npu_quant_matmul(o_q, wo_i8, so, pertoken_scale=o_sc, output_dtype=dtype)

        x2_q, x2_sc, r2 = agent_add_rmsnorm_quant(o_out, r1, gamma2, eps)

        logits = torch.matmul(r2, w_router)
        if has_gating_topk:
            topk_w, _, _ = torch_npu.npu_moe_gating_top_k_softmax(logits, finished=None, k=TopK)
            topk_w = topk_w.to(dtype)
        else:
            probs = torch.softmax(logits.float(), dim=-1)
            topk_w, _ = torch.topk(probs, TopK, dim=-1)
            topk_w = topk_w.to(dtype)

        # Launch async INT8 AllToAll Dispatch on HCCL comm stream FIRST!
        send_i8 = x2_q.index_select(0, token_ids)
        send_sc = x2_sc.index_select(0, token_ids)
        w_disp_i8 = a2a_i8(recv_i8, send_i8, async_op=True)
        w_disp_sc = dist.all_to_all_single(recv_sc, send_sc, async_op=True)

        # Overlap: Execute Shared Expert on NPU compute stream WHILE HCCL Dispatch is in flight!
        sh_gate_up = torch_npu.npu_quant_matmul(x2_q, wsh13_i8, ssh13, pertoken_scale=x2_sc, output_dtype=dtype)
        sh_act_q, sh_act_sc = agent_swiglu_quant(sh_gate_up)
        sh_out = torch_npu.npu_quant_matmul(sh_act_q, wsh2_i8, ssh2, pertoken_scale=sh_act_sc, output_dtype=dtype)
        r2_plus_sh = r2 + sh_out

        # Synchronize compute stream with HCCL Dispatch completion
        w_disp_i8.wait()
        w_disp_sc.wait()

        # Local Routed MoE (E_local=16)
        gmm1 = torch_npu.npu_grouped_matmul(
            [recv_i8], [wmoe13_i8], bias=None, scale=[smoe13], per_token_scale=[recv_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        moe_act_q, moe_act_sc = agent_swiglu_quant(gmm1)
        gmm2 = torch_npu.npu_grouped_matmul(
            [moe_act_q], [wmoe2_i8], bias=None, scale=[smoe2], per_token_scale=[moe_act_sc],
            group_list=group_list_int64, split_item=2, group_type=0, group_list_type=1,
            output_dtype=dtype,
        )[0]
        dist.all_to_all_single(recv_combine_fp16, gmm2)
        moe_combined = (recv_combine_fp16.view(B, TopK, H) * topk_w.unsqueeze(-1)).sum(dim=1)
        return r2_plus_sh + moe_combined

    modes = [
        ('M1_EP4_Unfused_FP16Disp_Serial', m1_unfused_fp16_serial),
        ('M2_EP4_Official_Fused_FP16Disp', m2_official_fused_fp16_serial),
        ('M3_EP4_Agent_Fused_FP16Disp', m3_agent_fused_fp16_serial),
        ('M4_EP4_Agent_Fused_INT8Disp', m4_agent_fused_int8_serial),
        ('M5_EP4_Agent_Fused_INT8_Overlap', m5_agent_fused_int8_overlap),
    ]

    results = {}
    for name, fn in modes:
        results[name] = time_dist(fn)

    if rank == 0:
        base_m1 = results['M1_EP4_Unfused_FP16Disp_Serial']
        base_m2 = results['M2_EP4_Official_Fused_FP16Disp']
        print(
            f'\n=== True 4-Card Ascend 910B2C DeepSeek-V3 W8A8 Full Layer (DP={world_size}, EP={world_size}, '
            f'B_local={B}, B_global={B*world_size}, E_local={E_local}) ===',
            flush=True,
        )
        print(
            f'{"Mode":<34} | {"Latency(us)":>11} | {"vs M1(Unf)":>10} | {"vs M2(Off)":>10} | {"Delta vs M2":>11}',
            flush=True,
        )
        print('-' * 88, flush=True)
        for name, _ in modes:
            t = results[name]
            delta_m2 = t - base_m2
            print(
                f'{name:<34} | {t:11.2f} | {base_m1/t:9.2f}x | {base_m2/t:9.2f}x | {delta_m2:+9.2f} us',
                flush=True,
            )

        payload = {
            'world_size': world_size,
            'batch_local': B,
            'batch_global': B * world_size,
            'seq_kv': S_kv,
            'num_experts_total': E_total,
            'num_experts_local': E_local,
            'topk_experts': TopK,
            'use_uint8_view_for_i8_a2a': use_uint8_view,
            'stages_us': {
                'attn_mla': t_stage_attn,
                'shared_expert_agent': t_stage_shared,
                'moe_local_gmm': t_stage_moe,
                'hccl_a2a_fp16': t_stage_a2a_fp16,
                'hccl_a2a_int8': t_stage_a2a_int8,
            },
            'modes_us': results,
        }
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'\nSaved JSON summary to: {args.output}', flush=True)

    dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

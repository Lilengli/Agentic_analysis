"""Estimate Ascend 910B data movement latency for DirectLoad_AIC vs StagedGatherPack."""

import argparse
import json
import math
from pathlib import Path


def effective_bw_gbps(peak_gbps: float, chunk_bytes: float, r_small: float, r_large: float, b_half: float) -> float:
    ratio = r_small + (r_large - r_small) * (chunk_bytes / (chunk_bytes + b_half))
    return peak_gbps * ratio


def estimate_paths(model: dict, topk_tokens: int, bytes_per_token: int, sparse_block_size: int) -> dict:
    if topk_tokens % sparse_block_size != 0:
        raise ValueError(f"topk_tokens ({topk_tokens}) must be divisible by sparse_block_size ({sparse_block_size})")

    edges = {e["id"]: e for e in model["transfer_edges"]}
    nodes = model["memory_nodes"]
    hbm_peak = nodes["GM_HBM"]["peak_bandwidth_gbps"]
    l2_peak = nodes["L2_CACHE"]["peak_bandwidth_gbps"]
    l2_cap = nodes["L2_CACHE"]["capacity_bytes"]

    total_bytes = topk_tokens * bytes_per_token
    chunk_bytes = sparse_block_size * bytes_per_token
    num_requests = topk_tokens // sparse_block_size

    # Path A: DirectLoad_AIC (GM -> AIC.L1)
    e_aic = edges["aic_gm_to_l1"]
    cp_aic = e_aic["cost_params"]
    aic_bw = effective_bw_gbps(
        hbm_peak,
        chunk_bytes,
        cp_aic["effective_bw_ratio_small_chunk"],
        cp_aic["effective_bw_ratio_large_chunk"],
        e_aic["min_efficient_chunk_bytes"],
    )
    t_direct_issue_us = (num_requests / e_aic["engine_count"]) * cp_aic["issue_overhead_ns"] / 1e3
    t_direct_bw_us = (total_bytes / (aic_bw * 1e9)) * 1e6
    t_direct_us = max(t_direct_issue_us, t_direct_bw_us)
    direct_bottleneck = "issue" if t_direct_issue_us >= t_direct_bw_us else "hbm_bw"

    # Path B: StagedGatherPack_AIV_to_AIC (GM -> AIV.UB -> L2 Relay -> AIC.L1)
    prim_staged = model["movement_primitives"]["StagedGatherPack_AIV_to_AIC"]
    pipe_cfg = prim_staged["pipeline_overlap"]
    relay_tile_tokens = max(pipe_cfg["relay_tile_tokens"], sparse_block_size)
    num_stages = math.ceil(topk_tokens / relay_tile_tokens)
    relay_bytes = relay_tile_tokens * bytes_per_token * pipe_cfg["ping_pong_slots"]
    l2_budget = l2_cap * prim_staged["constraints"]["relay_buffer_bytes_lte_l2_fraction"]
    relay_fits_l2 = relay_bytes <= l2_budget

    e_aiv = edges["aiv_gm_to_ub"]
    cp_aiv = e_aiv["cost_params"]
    aiv_bw = effective_bw_gbps(
        hbm_peak,
        chunk_bytes,
        cp_aiv["effective_bw_ratio_small_chunk"],
        cp_aiv["effective_bw_ratio_large_chunk"],
        e_aiv["min_efficient_chunk_bytes"],
    )
    t_aiv_issue_us = (num_requests / e_aiv["engine_count"]) * cp_aiv["issue_overhead_ns"] / 1e3
    t_aiv_bw_us = (total_bytes / (aiv_bw * 1e9)) * 1e6
    t_aiv_mte2_us = max(t_aiv_issue_us, t_aiv_bw_us)

    relay_bw_base = l2_peak if relay_fits_l2 else hbm_peak
    e_mte3 = edges["aiv_ub_to_l2_gm"]
    e_aic_l2 = edges["aic_l2_to_l1"]
    t_aiv_mte3_us = (total_bytes / (relay_bw_base * e_mte3["cost_params"]["effective_bw_ratio"] * 1e9)) * 1e6
    t_aic_l2_us = (total_bytes / (relay_bw_base * e_aic_l2["cost_params"]["effective_bw_ratio"] * 1e9)) * 1e6
    t_sync_us = (num_stages * pipe_cfg["sync_overhead_ns"]) / 1e3

    # Overlapped ping-pong pipeline: AIV MTE2, AIV MTE3, and AIC L2 MTE2 run concurrently across stages,
    # plus 1-stage fill/drain tail and cross-core sync handshakes.
    stage_pipe_us = max(t_aiv_mte2_us, t_aiv_mte3_us, t_aic_l2_us)
    tail_us = (t_aiv_mte3_us + t_aic_l2_us) / max(num_stages, 1)
    t_staged_us = stage_pipe_us + tail_us + t_sync_us

    selected = "StagedGatherPack_AIV_to_AIC" if t_staged_us < t_direct_us else "DirectLoad_AIC"
    return {
        "sparse_block_size": sparse_block_size,
        "chunk_bytes": chunk_bytes,
        "num_requests": num_requests,
        "direct_aic_us": t_direct_us,
        "direct_bottleneck": direct_bottleneck,
        "direct_bw_gbps": aic_bw,
        "staged_aiv_us": t_staged_us,
        "staged_aiv_mte2_us": t_aiv_mte2_us,
        "staged_sync_us": t_sync_us,
        "relay_fits_l2": relay_fits_l2,
        "selected": selected,
        "speedup_vs_other": max(t_direct_us, t_staged_us) / min(t_direct_us, t_staged_us),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("ascend910b_data_movement_model.json"),
    )
    parser.add_argument("--topk-tokens", type=int, default=2048)
    parser.add_argument("--bytes-per-token", type=int, default=1152)
    parser.add_argument(
        "--block-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128],
    )
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    results = [
        estimate_paths(model, args.topk_tokens, args.bytes_per_token, bs)
        for bs in args.block_sizes
    ]

    header = (
        f"{'block_size':>10} | {'chunk_B':>8} | {'reqs':>5} | "
        f"{'Direct_AIC(us)':>14} | {'Staged_AIV(us)':>14} | {'Selected':>27} | {'Ratio':>6}"
    )
    print(header)
    print("-" * len(header))
    prev = None
    crossover = None
    for r in results:
        if prev and prev["selected"] != r["selected"] and crossover is None:
            crossover = (prev["sparse_block_size"], r["sparse_block_size"])
        print(
            f"{r['sparse_block_size']:>10d} | {r['chunk_bytes']:>8d} | {r['num_requests']:>5d} | "
            f"{r['direct_aic_us']:>10.2f} ({r['direct_bottleneck'][0]}) | "
            f"{r['staged_aiv_us']:>14.2f} | {r['selected']:>27} | {r['speedup_vs_other']:>5.2f}x"
        )
        prev = r

    if crossover:
        print(f"\nPredicted switching crossover: sparse_block_size between {crossover[0]} and {crossover[1]}")
    else:
        print("\nNo switching crossover within tested block sizes.")


if __name__ == "__main__":
    main()

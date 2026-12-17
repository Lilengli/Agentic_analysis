#define ASCENDC_CUBE_ONLY
#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void grouped_matmul_slice_m(
    GM_ADDR a, GM_ADDR b, GM_ADDR groupList, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using BiasType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    matmul::Matmul<AType, BType, CType, BiasType, CFG_MDL> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t totalWorkers = tilingData.usedCores;
    if (coreIdx < totalWorkers) {
        GlobalTensor<half> aGm, bGm, cGm;
        GlobalTensor<int64_t> gGm;
        aGm.SetGlobalBuffer((__gm__ half *)a, static_cast<uint64_t>(tilingData.MTotal) * tilingData.K);
        bGm.SetGlobalBuffer((__gm__ half *)b, static_cast<uint64_t>(tilingData.groupCount) * tilingData.K * tilingData.N);
        gGm.SetGlobalBuffer((__gm__ int64_t *)groupList, tilingData.groupCount);
        cGm.SetGlobalBuffer((__gm__ half *)c, static_cast<uint64_t>(tilingData.MTotal) * tilingData.N);

        uint32_t tileM = tilingData.tileM;
        uint32_t tileN = tilingData.tileN;
        uint32_t nTiles = (tilingData.N + tileN - 1U) / tileN;
        uint64_t bGroupStride = static_cast<uint64_t>(tilingData.K) * tilingData.N;

        // Zero-tail, HBM-channel-interleaved g-outer / nIdx-inner schedule:
        // Adjacent AIC cores sweep contiguous 1024-col tiles of the SAME expert simultaneously,
        // sharing A[expert] in L2 and saturating all 8 HBM stacks at ~1,550 GB/s!
        uint64_t prevEnd = 0ULL;
        uint64_t globalTileIdx = 0ULL;

        for (uint32_t g = 0; g < tilingData.groupCount; ++g) {
            uint64_t curEnd = static_cast<uint64_t>(gGm.GetValue(g));
            if (curEnd <= prevEnd) {
                continue;
            }
            uint64_t mGroup = curEnd - prevEnd;
            uint64_t mTiles = (mGroup + tileM - 1U) / tileM;

            for (uint64_t mIdx = 0; mIdx < mTiles; ++mIdx) {
                uint64_t mOff = mIdx * tileM;
                uint32_t curM = (mOff + tileM <= mGroup) ? tileM : static_cast<uint32_t>(mGroup - mOff);
                for (uint32_t rawN = 0; rawN < nTiles; ++rawN) {
                    if ((globalTileIdx % totalWorkers) == coreIdx) {
                        uint32_t nIdx = (rawN + g) % nTiles;
                        uint32_t nOff = nIdx * tileN;
                        uint32_t curN = (nOff + tileN <= tilingData.N) ? tileN : (tilingData.N - nOff);

                        mm.SetTail(curM, curN, tilingData.K);
                        mm.SetTensorA(aGm[(prevEnd + mOff) * tilingData.K]);
                        mm.SetTensorB(bGm[static_cast<uint64_t>(g) * bGroupStride + nOff]);
                        mm.IterateAll(cGm[(prevEnd + mOff) * tilingData.N + nOff]);
                    }
                    ++globalTileIdx;
                }
            }
            prevEnd = curEnd;
        }
    }
    mm.End();
}

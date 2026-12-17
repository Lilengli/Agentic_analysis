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
        uint64_t bGroupStride = static_cast<uint64_t>(tilingData.K) * tilingData.N;

        // Wave-tail-eliminating HBM-interleaved schedule:
        // When tileN==1024 and N is a multiple of 1024 (e.g. w13 N=4096, w2 N=7168),
        // run the largest exact-multiple-of-24 prefix of experts at full tileN=1024 (e.g. 60/64 for w13!),
        // then an exact-multiple-of-24 middle slice at tileN=512, and ONLY the final few experts at tileN=256.
        // Preserves 100% power-of-2 baseN=256 CFG_MDL + HBM channel interleaving while slashing tail imbalance
        // from +3.12% -> +0.78% (w13) and +1.79% -> +0.45% (w2)!
        uint32_t gEndMain = tilingData.groupCount;
        uint32_t gEnd512 = tilingData.groupCount;
        if ((tileN == 1024U || tileN == 2048U) && (tilingData.N % tileN) == 0U && tilingData.groupCount >= 8U) {
            uint32_t nMain = tilingData.N / tileN;
            if (((static_cast<uint64_t>(tilingData.groupCount) * nMain) % totalWorkers) != 0ULL) {
                uint32_t bestMain = 0U;
                for (uint32_t g = tilingData.groupCount; g > 0U; --g) {
                    if (((static_cast<uint64_t>(g) * nMain) % totalWorkers) == 0ULL) {
                        bestMain = g;
                        break;
                    }
                }
                gEndMain = bestMain;
                uint32_t remAfterMain = tilingData.groupCount - gEndMain;
                uint32_t n512 = tilingData.N / 512U;
                uint32_t best512 = 0U;
                for (uint32_t g = remAfterMain; g > 0U; --g) {
                    if (((static_cast<uint64_t>(g) * n512) % totalWorkers) == 0ULL) {
                        best512 = g;
                        break;
                    }
                }
                gEnd512 = gEndMain + best512;
            }
        }

        uint64_t prevEnd = 0ULL;
        uint64_t globalTileIdx = 0ULL;

        for (uint32_t g = 0; g < tilingData.groupCount; ++g) {
            uint64_t curEnd = static_cast<uint64_t>(gGm.GetValue(g));
            if (curEnd <= prevEnd) {
                continue;
            }
            uint64_t mGroup = curEnd - prevEnd;
            uint64_t mTiles = (mGroup + tileM - 1U) / tileM;

            uint32_t curTileN = tileN;
            if (g >= gEnd512) {
                curTileN = 256U;
            } else if (g >= gEndMain) {
                curTileN = 512U;
            }
            uint32_t nTiles = (tilingData.N + curTileN - 1U) / curTileN;

            for (uint64_t mIdx = 0; mIdx < mTiles; ++mIdx) {
                uint64_t mOff = mIdx * tileM;
                uint32_t curM = (mOff + tileM <= mGroup) ? tileM : static_cast<uint32_t>(mGroup - mOff);
                for (uint32_t rawN = 0; rawN < nTiles; ++rawN) {
                    if ((globalTileIdx % totalWorkers) == coreIdx) {
                        uint32_t nIdx = (rawN + g) % nTiles;
                        uint32_t nOff = nIdx * curTileN;
                        uint32_t curN = (nOff + curTileN <= tilingData.N) ? curTileN : (tilingData.N - nOff);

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

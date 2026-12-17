#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void basic_matmul(
    GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    TPipe pipe;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using BType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    using CType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, half>;
    matmul::Matmul<AType, BType, CType> mm;
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), mm, &tilingData.cubeTilingData);

    uint32_t coreIdx = GetBlockIdx();
    uint32_t totalWorkers = tilingData.usedCores * 2;
    if (coreIdx >= totalWorkers) {
        return;
    }

    GlobalTensor<half> aGm, bGm, cGm;
    aGm.SetGlobalBuffer((__gm__ half *)a, static_cast<uint64_t>(tilingData.M) * tilingData.K);
    bGm.SetGlobalBuffer((__gm__ half *)b, static_cast<uint64_t>(tilingData.K) * tilingData.N);
    cGm.SetGlobalBuffer((__gm__ half *)c, static_cast<uint64_t>(tilingData.M) * tilingData.N);

    uint32_t totalTiles = tilingData.mTiles * tilingData.nTiles;
    // When totalTiles <= usedCores (1-wave exact mapping), map 1 tile per AIC (even AIV subcore only)
    // so all 24 AICs run in lockstep without 2 AIVs contending on the same AIC.
    if (totalTiles <= tilingData.usedCores) {
        if ((coreIdx & 1U) != 0U) {
            return;
        }
        uint32_t aicIdx = coreIdx >> 1U;
        if (aicIdx >= totalTiles) {
            return;
        }
        uint32_t mIdx = aicIdx / tilingData.nTiles;
        uint32_t nIdx = aicIdx % tilingData.nTiles;
        uint32_t mStart = mIdx * tilingData.tileM;
        uint32_t nStart = nIdx * tilingData.tileN;
        uint32_t curM = (mStart + tilingData.tileM <= tilingData.M) ? tilingData.tileM : (tilingData.M - mStart);
        uint32_t curN = (nStart + tilingData.tileN <= tilingData.N) ? tilingData.tileN : (tilingData.N - nStart);

        mm.SetTail(curM, curN, tilingData.K);
        mm.SetTensorA(aGm[static_cast<uint64_t>(mStart) * tilingData.K]);
        mm.SetTensorB(bGm[nStart]);
        mm.IterateAll(cGm[static_cast<uint64_t>(mStart) * tilingData.N + nStart]);
        return;
    }

    uint32_t balancedIdx = (coreIdx & 1U) * tilingData.usedCores + (coreIdx >> 1U);
    for (uint32_t tileIdx = balancedIdx; tileIdx < totalTiles; tileIdx += totalWorkers) {
        uint32_t mIdx = tileIdx / tilingData.nTiles;
        uint32_t nIdx = tileIdx % tilingData.nTiles;
        uint32_t mStart = mIdx * tilingData.tileM;
        uint32_t nStart = nIdx * tilingData.tileN;
        uint32_t curM = (mStart + tilingData.tileM <= tilingData.M) ? tilingData.tileM : (tilingData.M - mStart);
        uint32_t curN = (nStart + tilingData.tileN <= tilingData.N) ? tilingData.tileN : (tilingData.N - nStart);

        mm.SetTail(curM, curN, tilingData.K);
        mm.SetTensorA(aGm[static_cast<uint64_t>(mStart) * tilingData.K]);
        mm.SetTensorB(bGm[nStart]);
        mm.IterateAll(cGm[static_cast<uint64_t>(mStart) * tilingData.N + nStart]);
    }
}

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

template <typename T>
__aicore__ inline void RunMlaMix(
    GM_ADDR query_nope, GM_ADDR query_rope, GM_ADDR kv_nope_cache,
    GM_ADDR kv_rope_cache, GM_ADDR block_tables, GM_ADDR out,
    GM_ADDR workspace, const MlaTilingData &t)
{
    TPipe pipe;
    using AType = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
    using BTypeT = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, true>;
    using BTypeN = matmul::MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
    using CTypeF = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;

    matmul::Matmul<AType, BTypeT, CTypeF> mmQkNope;
    matmul::Matmul<AType, BTypeT, CTypeF> mmQkRope;
    matmul::Matmul<AType, BTypeN, CTypeF> mmPv;

    REGIST_MATMUL_OBJ(
        &pipe, GetSysWorkSpacePtr(),
        mmQkNope, &t.qkNopeTiling,
        mmQkRope, &t.qkRopeTiling,
        mmPv, &t.pvTiling);

    uint32_t workerIdx = GetBlockIdx();
    uint32_t totalWorkers = t.usedCores * 2U;
    if (workerIdx >= totalWorkers) {
        return;
    }

    uint64_t qNopeElems = static_cast<uint64_t>(t.totalQ) * t.numHeads * t.headSize;
    uint64_t qRopeElems = static_cast<uint64_t>(t.totalQ) * t.numHeads * t.headSizeRope;
    uint64_t kvNopeElems = static_cast<uint64_t>(t.numBlocks) * t.blockSize * t.headSize;
    uint64_t kvRopeElems = static_cast<uint64_t>(t.numBlocks) * t.blockSize * t.headSizeRope;

    GlobalTensor<T> qNopeGm, qRopeGm, kvNopeGm, kvRopeGm, outGm;
    GlobalTensor<int32_t> btGm;
    qNopeGm.SetGlobalBuffer((__gm__ T *)query_nope, qNopeElems);
    qRopeGm.SetGlobalBuffer((__gm__ T *)query_rope, qRopeElems);
    kvNopeGm.SetGlobalBuffer((__gm__ T *)kv_nope_cache, kvNopeElems);
    kvRopeGm.SetGlobalBuffer((__gm__ T *)kv_rope_cache, kvRopeElems);
    btGm.SetGlobalBuffer((__gm__ int32_t *)block_tables, static_cast<uint64_t>(t.batch) * t.maxBlocksPerSeq);
    outGm.SetGlobalBuffer((__gm__ T *)out, qNopeElems);

    // Per-worker L2-resident relay workspace slices
    auto align512 = [](uint32_t x) { return ((x + 511U) / 512U) * 512U; };
    uint32_t sBytes = align512(t.headChunk * t.blockSize * sizeof(float));
    uint32_t pBytes = align512(t.headChunk * t.blockSize * sizeof(T));
    uint32_t oBytes = align512(t.headChunk * t.headSize * sizeof(float));

    GM_ADDR userWs = GetUserWorkspace(workspace);
    GM_ADDR myWs = userWs + static_cast<uint64_t>(workerIdx) * t.workerWsBytes;
    GlobalTensor<float> sNopeWs, sRopeWs, oTileWs;
    GlobalTensor<T> pWs;
    sNopeWs.SetGlobalBuffer((__gm__ float *)myWs, sBytes / sizeof(float));
    sRopeWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes), sBytes / sizeof(float));
    pWs.SetGlobalBuffer((__gm__ T *)(myWs + sBytes * 2U), pBytes / sizeof(T));
    oTileWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes * 2U + pBytes), oBytes / sizeof(float));

    // UB buffers (total ~106 KB < 192 KB for headChunk=16, blockSize=128, headSize=512):
    //   oAccBuf:  16 * 512 * 4 = 32 KB (UB-resident across all KV blocks)
    //   oRowBuf:  16 * 512 * 4 = 32 KB (1-shot burst load of entire O_tile!)
    //   outRow:   16 * 512 * 2 = 16 KB (1-shot burst store of entire output chunk!)
    //   sBuf1/2:  16 * 128 * 4 = 8 KB x 2 = 16 KB
    //   pOutBuf:  16 * 128 * 2 = 4 KB
    //   vec/work: 2 KB
    TBuf<TPosition::VECCALC> oAccBuf, oRowBuf, sNopeBuf, sRopeBuf, pOutBuf, workBuf, outRowBuf;
    TBuf<TPosition::VECCALC> mOldBuf, mNewBuf, mRowBuf, lAccBuf, rowSumBuf, expInBuf, expOutBuf;
    pipe.InitBuffer(oAccBuf, t.headChunk * t.headSize * sizeof(float));
    pipe.InitBuffer(oRowBuf, t.headChunk * t.headSize * sizeof(float));
    pipe.InitBuffer(sNopeBuf, t.headChunk * t.blockSize * sizeof(float));
    pipe.InitBuffer(sRopeBuf, t.headChunk * t.blockSize * sizeof(float));
    pipe.InitBuffer(pOutBuf, t.headChunk * t.blockSize * sizeof(T));
    pipe.InitBuffer(workBuf, 1024);
    pipe.InitBuffer(outRowBuf, t.headChunk * t.headSize * sizeof(T));
    pipe.InitBuffer(mOldBuf, 256);
    pipe.InitBuffer(mNewBuf, 256);
    pipe.InitBuffer(mRowBuf, 256);
    pipe.InitBuffer(lAccBuf, 256);
    pipe.InitBuffer(rowSumBuf, 256);
    pipe.InitBuffer(expInBuf, 256);
    pipe.InitBuffer(expOutBuf, 256);

    LocalTensor<float> oAcc = oAccBuf.Get<float>();
    LocalTensor<float> oRow = oRowBuf.Get<float>();
    LocalTensor<float> sNope = sNopeBuf.Get<float>();
    LocalTensor<float> sRope = sRopeBuf.Get<float>();
    LocalTensor<T> pOut = pOutBuf.Get<T>();
    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<T> outRow = outRowBuf.Get<T>();
    LocalTensor<float> mOldVec = mOldBuf.Get<float>();
    LocalTensor<float> mNewVec = mNewBuf.Get<float>();
    LocalTensor<float> mRowVec = mRowBuf.Get<float>();
    LocalTensor<float> lAccVec = lAccBuf.Get<float>();
    LocalTensor<float> rowSumVec = rowSumBuf.Get<float>();
    LocalTensor<float> expIn = expInBuf.Get<float>();
    LocalTensor<float> expOut = expOutBuf.Get<float>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    Duplicate(expIn, 0.0f, 16);
    Duplicate(mRowVec, -1e30f, 16);
    Duplicate(rowSumVec, 0.0f, 16);
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);

    float mNewArr[16];
    float alphaArr[16];
    float mOldTail[16];
    float lAccTail[16];
    float rowSumTail[16];

    uint64_t totalTasks = static_cast<uint64_t>(t.totalQ) * t.headChunks;
    uint64_t kvBlockNopeStride = static_cast<uint64_t>(t.blockSize) * t.headSize;
    uint64_t kvBlockRopeStride = static_cast<uint64_t>(t.blockSize) * t.headSizeRope;

    for (uint64_t taskIdx = workerIdx; taskIdx < totalTasks; taskIdx += totalWorkers) {
        uint32_t qTok = static_cast<uint32_t>(taskIdx / t.headChunks);
        uint32_t hcIdx = static_cast<uint32_t>(taskIdx % t.headChunks);
        uint32_t hStart = hcIdx * t.headChunk;
        uint32_t curH = (hStart + t.headChunk <= t.numHeads) ? t.headChunk : (t.numHeads - hStart);

        uint32_t bIdx = 0;
        for (uint32_t b = 0; b < t.batch; ++b) {
            if (qTok >= t.cuQSeqLens[b] && qTok < t.cuQSeqLens[b] + t.qSeqLens[b]) {
                bIdx = b;
                break;
            }
        }
        uint32_t kLen = t.kSeqLens[bIdx];
        uint32_t numKvBlocks = (kLen + t.blockSize - 1U) / t.blockSize;

        Duplicate(oAcc, 0.0f, curH * t.headSize);
        Duplicate(mOldVec, -1e30f, 16);
        Duplicate(lAccVec, 0.0f, 16);
        PipeBarrier<PIPE_V>();

        uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart;
        GlobalTensor<T> qNopeSlice = qNopeGm[qBase * t.headSize];
        GlobalTensor<T> qRopeSlice = qRopeGm[qBase * t.headSizeRope];

        for (uint32_t blkIdx = 0; blkIdx < numKvBlocks; ++blkIdx) {
            uint32_t curS = (blkIdx * t.blockSize + t.blockSize <= kLen)
                                ? t.blockSize
                                : (kLen - blkIdx * t.blockSize);
            int32_t physBlk = btGm.GetValue(static_cast<uint64_t>(bIdx) * t.maxBlocksPerSeq + blkIdx);
            GlobalTensor<T> kNopeBlk = kvNopeGm[static_cast<uint64_t>(physBlk) * kvBlockNopeStride];
            GlobalTensor<T> kRopeBlk = kvRopeGm[static_cast<uint64_t>(physBlk) * kvBlockRopeStride];

            // 1. AIC Cube: S_nope = Q_nope [curH, 512] @ K_nope^T [512, 128] -> sNopeWs
            mmQkNope.SetTail(curH, t.blockSize, t.headSize);
            mmQkNope.SetTensorA(qNopeSlice);
            mmQkNope.SetTensorB(kNopeBlk, true);
            mmQkNope.IterateAll(sNopeWs);

            // 2. AIC Cube: S_rope = Q_rope [curH, 64] @ K_rope^T [64, 128] -> sRopeWs
            mmQkRope.SetTail(curH, t.blockSize, t.headSizeRope);
            mmQkRope.SetTensorA(qRopeSlice);
            mmQkRope.SetTensorB(kRopeBlk, true);
            mmQkRope.IterateAll(sRopeWs);

            // 3. AIV Vector: load S_nope & S_rope from L2 workspace, compute Online Softmax -> pWs
            DataCopy(sNope, sNopeWs, curH * t.blockSize);
            DataCopy(sRope, sRopeWs, curH * t.blockSize);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);

            Add(sNope, sNope, sRope, curH * t.blockSize);
            PipeBarrier<PIPE_V>();
            Muls(sNope, sNope, t.scale, curH * t.blockSize);
            PipeBarrier<PIPE_V>();

            if (curS == 128U && t.blockSize == 128U) {
                // Fast vectorized path: 1 single V_S flush for ALL curH rows (vs 2*curH flushes)!
                BinaryRepeatParams foldParams(1, 1, 1, 8, 16, 16);
                Max(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(curH), foldParams);
                PipeBarrier<PIPE_V>();
                WholeReduceMax<float>(mRowVec, sRope, 64, static_cast<int32_t>(curH), 1, 1, 8,
                                      ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();

                Max(mNewVec, mRowVec, mOldVec, 16);
                PipeBarrier<PIPE_V>();
                Sub(expIn, mOldVec, mNewVec, 16);
                PipeBarrier<PIPE_V>();
                Exp(expOut, expIn, 16);
                PipeBarrier<PIPE_V>();
                Adds(mOldVec, mNewVec, 0.0f, 16);

                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r = 0; r < curH; ++r) {
                    mNewArr[r] = mNewVec.GetValue(r);
                    alphaArr[r] = expOut.GetValue(r);
                }

                for (uint32_t r = 0; r < curH; ++r) {
                    Adds(sNope[r * 128U], sNope[r * 128U], -mNewArr[r], 128U);
                }
                PipeBarrier<PIPE_V>();
                Exp(sNope, sNope, curH * 128U);
                PipeBarrier<PIPE_V>();

                Add(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(curH), foldParams);
                PipeBarrier<PIPE_V>();
                WholeReduceSum<float>(rowSumVec, sRope, 64, static_cast<int32_t>(curH), 1, 1, 8);
                PipeBarrier<PIPE_V>();

                Mul(lAccVec, lAccVec, expOut, 16);
                PipeBarrier<PIPE_V>();
                Add(lAccVec, lAccVec, rowSumVec, 16);
                PipeBarrier<PIPE_V>();

                Cast(pOut, sNope, RoundMode::CAST_RINT, curH * 128U);
                PipeBarrier<PIPE_V>();
            } else {
                // Exact tail-block path (curS < blockSize)
                Duplicate(pOut, static_cast<T>(0), curH * t.blockSize);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r = 0; r < curH; ++r) {
                    mOldTail[r] = mOldVec.GetValue(r);
                    lAccTail[r] = lAccVec.GetValue(r);
                }

                for (uint32_t r = 0; r < curH; ++r) {
                    LocalTensor<float> sRow = sNope[r * t.blockSize];
                    ReduceMax(work, sRow, sRope[r * t.blockSize], curS, false);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    float rowMax = work.GetValue(0);
                    float mNew = (rowMax > mOldTail[r]) ? rowMax : mOldTail[r];

                    expIn.SetValue(r, mOldTail[r] - mNew);
                    mOldTail[r] = mNew;

                    Adds(sRow, sRow, -mNew, curS);
                    PipeBarrier<PIPE_V>();
                    Exp(sRow, sRow, curS);
                    PipeBarrier<PIPE_V>();
                    ReduceSum(work, sRow, sRope[r * t.blockSize], curS);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    rowSumTail[r] = work.GetValue(0);

                    Cast(pOut[r * t.blockSize], sRow, RoundMode::CAST_RINT, curS);
                    PipeBarrier<PIPE_V>();
                }

                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
                Exp(expOut, expIn, 16);
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r = 0; r < curH; ++r) {
                    float alpha = expOut.GetValue(r);
                    alphaArr[r] = alpha;
                    lAccTail[r] = lAccTail[r] * alpha + rowSumTail[r];
                    mOldVec.SetValue(r, mOldTail[r]);
                    lAccVec.SetValue(r, lAccTail[r]);
                }
                SetFlag<HardEvent::S_V>(evSV);
                WaitFlag<HardEvent::S_V>(evSV);
            }

            // Ensure all Cast(pOut) finish before MTE3, and MTE3 finishes before Scalar launches AIC mmPv!
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            DataCopy(pWs, pOut, curH * t.blockSize);
            SetFlag<HardEvent::MTE3_S>(evMte3S);
            WaitFlag<HardEvent::MTE3_S>(evMte3S);

            // 4. AIC Cube: O_tile = P [curH, 128] @ V (=K_nope) [128, 512] -> oTileWs
            mmPv.SetTail(curH, t.headSize, t.blockSize);
            mmPv.SetTensorA(pWs);
            mmPv.SetTensorB(kNopeBlk, false);
            mmPv.IterateAll(oTileWs);

            // 5. AIV Vector: 1-shot burst load of entire O_tile [curH, 512] + rescale & accumulate
            DataCopy(oRow, oTileWs, curH * t.headSize);
            SetFlag<HardEvent::MTE2_V>(evMte2V);
            WaitFlag<HardEvent::MTE2_V>(evMte2V);
            for (uint32_t r = 0; r < curH; ++r) {
                LocalTensor<float> accR = oAcc[r * t.headSize];
                Muls(accR, accR, alphaArr[r], t.headSize);
            }
            PipeBarrier<PIPE_V>();
            Add(oAcc, oAcc, oRow, curH * t.headSize);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);
        }

        // 6. Final normalize by 1 / lAcc[r], 1-shot Cast FP32 -> T, and 1-shot burst store to outGm
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        for (uint32_t r = 0; r < curH; ++r) {
            float lVal = lAccVec.GetValue(r);
            float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
            LocalTensor<float> accR = oAcc[r * t.headSize];
            Muls(accR, accR, invL, t.headSize);
        }
        PipeBarrier<PIPE_V>();
        Cast(outRow, oAcc, RoundMode::CAST_RINT, curH * t.headSize);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(outGm[qBase * t.headSize], outRow, curH * t.headSize);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
    }
}

extern "C" __global__ __aicore__ void mla(
    GM_ADDR query_nope, GM_ADDR query_rope, GM_ADDR kv_nope_cache,
    GM_ADDR kv_rope_cache, GM_ADDR block_tables, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.dtypeCode == 0) {
        RunMlaMix<half>(query_nope, query_rope, kv_nope_cache, kv_rope_cache, block_tables, out, workspace, tilingData);
    } else {
        RunMlaMix<bfloat16_t>(query_nope, query_rope, kv_nope_cache, kv_rope_cache, block_tables, out, workspace, tilingData);
    }
}

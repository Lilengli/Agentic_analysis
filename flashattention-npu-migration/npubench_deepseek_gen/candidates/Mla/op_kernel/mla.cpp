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

    // UB buffers (total ~172.5 KB < 192 KB for headChunk=64, blockSize=128, headSize=512):
    //   oAccBuf:   64 * 512 * 4 = 128 KB (UB-resident across all KV blocks!)
    //   sharedBuf: 40 KB reused cleanly across non-overlapping phases:
    //     - Softmax (32-row half): sNope (16 KB) + sRope (16 KB) + pOut (8 KB) = 40 KB
    //     - O_tile load (16-row chunk): oRow (32 KB) <= 40 KB
    //     - Final store (32-row half): outRow (32 KB) <= 40 KB
    //   vec/work:  4.5 KB
    constexpr uint32_t kSoftmaxStep = 32U;
    constexpr uint32_t kORowStep = 16U;
    constexpr uint32_t kOutStoreStep = 32U;
    constexpr uint32_t kSharedBytes = 40960U;  // 40 KB

    TBuf<TPosition::VECCALC> oAccBuf, sharedBuf, workBuf;
    TBuf<TPosition::VECCALC> mOldBuf, mNewBuf, mRowBuf, lAccBuf, rowSumBuf, expInBuf, expOutBuf;
    pipe.InitBuffer(oAccBuf, t.headChunk * t.headSize * sizeof(float));
    pipe.InitBuffer(sharedBuf, kSharedBytes);
    pipe.InitBuffer(workBuf, 1024);
    pipe.InitBuffer(mOldBuf, 512);
    pipe.InitBuffer(mNewBuf, 512);
    pipe.InitBuffer(mRowBuf, 512);
    pipe.InitBuffer(lAccBuf, 512);
    pipe.InitBuffer(rowSumBuf, 512);
    pipe.InitBuffer(expInBuf, 512);
    pipe.InitBuffer(expOutBuf, 512);

    LocalTensor<float> oAcc = oAccBuf.Get<float>();
    LocalTensor<float> sharedF = sharedBuf.Get<float>();
    LocalTensor<T> sharedT = sharedBuf.Get<T>();
    LocalTensor<float> sNope = sharedF[0];           // [0..4095]   = 16 KB (32 x 128 float)
    LocalTensor<float> sRope = sharedF[4096];        // [4096..8191]= 16 KB (32 x 128 float)
    LocalTensor<T> pOut = sharedT[16384];            // byte 32768..40959 = 8 KB (32 x 128 half/bf16)
    LocalTensor<float> oRow = sharedF[0];            // [0..8191]   = 32 KB (16 x 512 float)
    LocalTensor<T> outRow = sharedT[0];              // [0..16383]  = 32 KB (32 x 512 half/bf16)
    LocalTensor<float> work = workBuf.Get<float>();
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

    Duplicate(expIn, 0.0f, 64);
    Duplicate(mRowVec, -1e30f, 64);
    Duplicate(rowSumVec, 0.0f, 64);
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);

    float mNewArr[64];
    float alphaArr[64];
    float mOldTail[32];
    float lAccTail[32];
    float rowSumTail[32];

    uint64_t baseTasks = static_cast<uint64_t>(t.totalQ) * t.headChunks;
    uint64_t totalTasks = baseTasks * t.numSplits;
    uint64_t kvBlockNopeStride = static_cast<uint64_t>(t.blockSize) * t.headSize;
    uint64_t kvBlockRopeStride = static_cast<uint64_t>(t.blockSize) * t.headSizeRope;

    // Optional Split-KV L2-resident partial buffers (used only when t.numSplits > 1)
    auto align512u64 = [](uint64_t x) { return ((x + 511ULL) / 512ULL) * 512ULL; };
    uint64_t splitOStride = static_cast<uint64_t>(t.headChunk) * t.headSize;
    uint64_t splitOBytes = align512u64(totalTasks * splitOStride * sizeof(float));
    uint64_t splitMLBytes = align512u64(totalTasks * 64ULL * sizeof(float));
    GM_ADDR splitBase = userWs + t.splitWsOffset;
    GlobalTensor<float> splitOGm, splitMGm, splitLGm;
    if (t.numSplits > 1U) {
        splitOGm.SetGlobalBuffer((__gm__ float *)splitBase, splitOBytes / sizeof(float));
        splitMGm.SetGlobalBuffer((__gm__ float *)(splitBase + splitOBytes), splitMLBytes / sizeof(float));
        splitLGm.SetGlobalBuffer((__gm__ float *)(splitBase + splitOBytes + splitMLBytes), splitMLBytes / sizeof(float));
    }

    // Distribute tasks across ALL 24 AICs first (sub0 of AIC 0..23, then sub1 of AIC 0..23)
    uint32_t balancedIdx = (workerIdx & 1U) * t.usedCores + (workerIdx >> 1U);

    for (uint64_t taskIdx = balancedIdx; taskIdx < totalTasks; taskIdx += totalWorkers) {
        uint64_t baseIdx = (t.numSplits > 1U) ? (taskIdx / t.numSplits) : taskIdx;
        uint32_t splitId = (t.numSplits > 1U) ? static_cast<uint32_t>(taskIdx % t.numSplits) : 0U;
        uint32_t qTok = static_cast<uint32_t>(baseIdx / t.headChunks);
        uint32_t hcIdx = static_cast<uint32_t>(baseIdx % t.headChunks);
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
        uint32_t blkStart = (t.numSplits > 1U) ? ((numKvBlocks * splitId) / t.numSplits) : 0U;
        uint32_t blkEnd = (t.numSplits > 1U) ? ((numKvBlocks * (splitId + 1U)) / t.numSplits) : numKvBlocks;

        Duplicate(mOldVec, -1e30f, 64);
        Duplicate(lAccVec, 0.0f, 64);
        PipeBarrier<PIPE_V>();

        uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart;
        GlobalTensor<T> qNopeSlice = qNopeGm[qBase * t.headSize];
        GlobalTensor<T> qRopeSlice = qRopeGm[qBase * t.headSizeRope];

        for (uint32_t blkIdx = blkStart; blkIdx < blkEnd; ++blkIdx) {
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

            // 3. AIV Vector: process Online Softmax in 32-row halves using 40 KB shared scratch -> pWs
            for (uint32_t hOff = 0; hOff < curH; hOff += kSoftmaxStep) {
                uint32_t halfH = (hOff + kSoftmaxStep <= curH) ? kSoftmaxStep : (curH - hOff);
                uint32_t halfElems = halfH * t.blockSize;

                DataCopy(sNope, sNopeWs[hOff * t.blockSize], halfElems);
                DataCopy(sRope, sRopeWs[hOff * t.blockSize], halfElems);
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);

                Add(sNope, sNope, sRope, halfElems);
                PipeBarrier<PIPE_V>();
                Muls(sNope, sNope, t.scale, halfElems);
                PipeBarrier<PIPE_V>();

                if (curS == 128U && t.blockSize == 128U) {
                    BinaryRepeatParams foldParams(1, 1, 1, 8, 16, 16);
                    Max(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(halfH), foldParams);
                    PipeBarrier<PIPE_V>();
                    WholeReduceMax<float>(mRowVec[hOff], sRope, 64, static_cast<int32_t>(halfH), 1, 1, 8,
                                          ReduceOrder::ORDER_ONLY_VALUE);
                    PipeBarrier<PIPE_V>();

                    Max(mNewVec[hOff], mRowVec[hOff], mOldVec[hOff], 32);
                    PipeBarrier<PIPE_V>();
                    Sub(expIn[hOff], mOldVec[hOff], mNewVec[hOff], 32);
                    PipeBarrier<PIPE_V>();
                    Exp(expOut[hOff], expIn[hOff], 32);
                    PipeBarrier<PIPE_V>();
                    Adds(mOldVec[hOff], mNewVec[hOff], 0.0f, 32);

                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    for (uint32_t r = 0; r < halfH; ++r) {
                        mNewArr[hOff + r] = mNewVec.GetValue(hOff + r);
                        alphaArr[hOff + r] = expOut.GetValue(hOff + r);
                    }

                    for (uint32_t r = 0; r < halfH; ++r) {
                        Adds(sNope[r * 128U], sNope[r * 128U], -mNewArr[hOff + r], 128U);
                    }
                    PipeBarrier<PIPE_V>();
                    Exp(sNope, sNope, halfElems);
                    PipeBarrier<PIPE_V>();

                    Add(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(halfH), foldParams);
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum<float>(rowSumVec[hOff], sRope, 64, static_cast<int32_t>(halfH), 1, 1, 8);
                    PipeBarrier<PIPE_V>();

                    Mul(lAccVec[hOff], lAccVec[hOff], expOut[hOff], 32);
                    PipeBarrier<PIPE_V>();
                    Add(lAccVec[hOff], lAccVec[hOff], rowSumVec[hOff], 32);
                    PipeBarrier<PIPE_V>();

                    Cast(pOut, sNope, RoundMode::CAST_RINT, halfElems);
                    PipeBarrier<PIPE_V>();
                } else {
                    Duplicate(pOut, static_cast<T>(0), halfElems);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    for (uint32_t r = 0; r < halfH; ++r) {
                        mOldTail[r] = mOldVec.GetValue(hOff + r);
                        lAccTail[r] = lAccVec.GetValue(hOff + r);
                    }

                    for (uint32_t r = 0; r < halfH; ++r) {
                        LocalTensor<float> sRow = sNope[r * t.blockSize];
                        ReduceMax(work, sRow, sRope[r * t.blockSize], curS, false);
                        SetFlag<HardEvent::V_S>(evVS);
                        WaitFlag<HardEvent::V_S>(evVS);
                        float rowMax = work.GetValue(0);
                        float mNew = (rowMax > mOldTail[r]) ? rowMax : mOldTail[r];

                        expIn.SetValue(hOff + r, mOldTail[r] - mNew);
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
                    Exp(expOut[hOff], expIn[hOff], 32);
                    SetFlag<HardEvent::V_S>(evVS);
                    WaitFlag<HardEvent::V_S>(evVS);
                    for (uint32_t r = 0; r < halfH; ++r) {
                        float alpha = expOut.GetValue(hOff + r);
                        alphaArr[hOff + r] = alpha;
                        lAccTail[r] = lAccTail[r] * alpha + rowSumTail[r];
                        mOldVec.SetValue(hOff + r, mOldTail[r]);
                        lAccVec.SetValue(hOff + r, lAccTail[r]);
                    }
                    SetFlag<HardEvent::S_V>(evSV);
                    WaitFlag<HardEvent::S_V>(evSV);
                }

                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(pWs[hOff * t.blockSize], pOut, halfElems);
                if (hOff + kSoftmaxStep < curH) {
                    SetFlag<HardEvent::MTE3_V>(evMte3V);
                    WaitFlag<HardEvent::MTE3_V>(evMte3V);
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }
            }
            // Ensure MTE3 write to pWs completes before Scalar launches AIC mmPv!
            SetFlag<HardEvent::MTE3_S>(evMte3S);
            WaitFlag<HardEvent::MTE3_S>(evMte3S);
            SetFlag<HardEvent::V_MTE2>(evVMte2);
            WaitFlag<HardEvent::V_MTE2>(evVMte2);

            // 4. AIC Cube: O_tile = P [curH, 128] @ V (=K_nope) [128, 512] -> oTileWs
            mmPv.SetTail(curH, t.headSize, t.blockSize);
            mmPv.SetTensorA(pWs);
            mmPv.SetTensorB(kNopeBlk, false);
            mmPv.IterateAll(oTileWs);

            // 5. AIV Vector: on first block of split, 1-shot 128 KB burst copy directly into oAcc!
            // On subsequent blocks, overlap Muls(oAcc, alpha) with MTE2 DataCopy(oRow, oTileWs)!
            if (blkIdx == blkStart) {
                DataCopy(oAcc, oTileWs, curH * t.headSize);
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
            } else {
                for (uint32_t r0 = 0; r0 < curH; r0 += kORowStep) {
                    uint32_t rCnt = (r0 + kORowStep <= curH) ? kORowStep : (curH - r0);
                    DataCopy(oRow, oTileWs[r0 * t.headSize], rCnt * t.headSize);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    for (uint32_t dr = 0; dr < rCnt; ++dr) {
                        LocalTensor<float> accR = oAcc[(r0 + dr) * t.headSize];
                        Muls(accR, accR, alphaArr[r0 + dr], t.headSize);
                    }
                    PipeBarrier<PIPE_V>();
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);
                    Add(oAcc[r0 * t.headSize], oAcc[r0 * t.headSize], oRow, rCnt * t.headSize);
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }
            }
        }

        if (t.numSplits == 1U) {
            // 6a. Single-split: final normalize by 1 / lAcc[r], cast FP32 -> T, burst store to outGm
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            for (uint32_t r0 = 0; r0 < curH; r0 += kOutStoreStep) {
                uint32_t rCnt = (r0 + kOutStoreStep <= curH) ? kOutStoreStep : (curH - r0);
                for (uint32_t dr = 0; dr < rCnt; ++dr) {
                    float lVal = lAccVec.GetValue(r0 + dr);
                    float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
                    LocalTensor<float> accR = oAcc[(r0 + dr) * t.headSize];
                    Muls(accR, accR, invL, t.headSize);
                }
                PipeBarrier<PIPE_V>();
                Cast(outRow, oAcc[r0 * t.headSize], RoundMode::CAST_RINT, rCnt * t.headSize);
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(outGm[(qBase + r0) * t.headSize], outRow, rCnt * t.headSize);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
            }
            SetFlag<HardEvent::MTE3_S>(evMte3S);
            WaitFlag<HardEvent::MTE3_S>(evMte3S);
        } else {
            // 6b. Multi-split: flush partial (oAcc, mOldVec, lAccVec) to L2 Split-KV workspace
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            DataCopy(splitOGm[taskIdx * splitOStride], oAcc, curH * t.headSize);
            DataCopy(splitMGm[taskIdx * 64ULL], mOldVec, 64);
            DataCopy(splitLGm[taskIdx * 64ULL], lAccVec, 64);
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
            SetFlag<HardEvent::MTE3_S>(evMte3S);
            WaitFlag<HardEvent::MTE3_S>(evMte3S);
        }
    }

    // Phase B: Parallel 32-row Split-KV merge across all 48 AIV workers (L2-resident, ~8 us)
    if (t.numSplits > 1U) {
        SyncAll<true>();
        uint32_t halvesPerChunk = (t.headChunk + kSoftmaxStep - 1U) / kSoftmaxStep;
        uint64_t totalMergeTasks = baseTasks * halvesPerChunk;
        for (uint64_t mIdx = workerIdx; mIdx < totalMergeTasks; mIdx += totalWorkers) {
            uint64_t baseIdx = mIdx / halvesPerChunk;
            uint32_t halfId = static_cast<uint32_t>(mIdx % halvesPerChunk);
            uint32_t qTok = static_cast<uint32_t>(baseIdx / t.headChunks);
            uint32_t hcIdx = static_cast<uint32_t>(baseIdx % t.headChunks);
            uint32_t hStart = hcIdx * t.headChunk;
            uint32_t curH = (hStart + t.headChunk <= t.numHeads) ? t.headChunk : (t.numHeads - hStart);
            uint32_t hOff = halfId * kSoftmaxStep;
            if (hOff >= curH) {
                continue;
            }
            uint32_t halfH = (hOff + kSoftmaxStep <= curH) ? kSoftmaxStep : (curH - hOff);
            uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart + hOff;

            // Pass 1: find global max m_global[0..31] across splits
            Duplicate(mOldVec, -1e30f, 32);
            Duplicate(lAccVec, 0.0f, 32);
            PipeBarrier<PIPE_V>();
            for (uint32_t s = 0; s < t.numSplits; ++s) {
                uint64_t splitTaskIdx = baseIdx * t.numSplits + s;
                DataCopy(mNewVec, splitMGm[splitTaskIdx * 64ULL + hOff], 32);
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);
                Max(mOldVec, mOldVec, mNewVec, 32);
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
            }

            // Pass 2: accumulate w_s * O_s and w_s * l_s across splits
            for (uint32_t s = 0; s < t.numSplits; ++s) {
                uint64_t splitTaskIdx = baseIdx * t.numSplits + s;
                DataCopy(mNewVec, splitMGm[splitTaskIdx * 64ULL + hOff], 32);
                DataCopy(rowSumVec, splitLGm[splitTaskIdx * 64ULL + hOff], 32);
                SetFlag<HardEvent::MTE2_V>(evMte2V);
                WaitFlag<HardEvent::MTE2_V>(evMte2V);

                Sub(expIn, mNewVec, mOldVec, 32);
                PipeBarrier<PIPE_V>();
                Exp(expOut, expIn, 32);
                PipeBarrier<PIPE_V>();
                Mul(rowSumVec, rowSumVec, expOut, 32);
                PipeBarrier<PIPE_V>();
                Add(lAccVec, lAccVec, rowSumVec, 32);

                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r = 0; r < halfH; ++r) {
                    alphaArr[r] = expOut.GetValue(r);
                }

                for (uint32_t r0 = 0; r0 < halfH; r0 += kORowStep) {
                    uint32_t rCnt = (r0 + kORowStep <= halfH) ? kORowStep : (halfH - r0);
                    DataCopy(oRow, splitOGm[splitTaskIdx * splitOStride + (hOff + r0) * t.headSize],
                             rCnt * t.headSize);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);
                    for (uint32_t dr = 0; dr < rCnt; ++dr) {
                        Muls(oRow[dr * t.headSize], oRow[dr * t.headSize], alphaArr[r0 + dr], t.headSize);
                    }
                    PipeBarrier<PIPE_V>();
                    if (s == 0U) {
                        Adds(oAcc[r0 * t.headSize], oRow, 0.0f, rCnt * t.headSize);
                    } else {
                        Add(oAcc[r0 * t.headSize], oAcc[r0 * t.headSize], oRow, rCnt * t.headSize);
                    }
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }
            }

            // Normalize by 1 / lAcc, cast FP32 -> T, and 1-shot burst store [halfH, 512] to outGm
            SetFlag<HardEvent::V_S>(evVS);
            WaitFlag<HardEvent::V_S>(evVS);
            for (uint32_t r = 0; r < halfH; ++r) {
                float lVal = lAccVec.GetValue(r);
                float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
                Muls(oAcc[r * t.headSize], oAcc[r * t.headSize], invL, t.headSize);
            }
            PipeBarrier<PIPE_V>();
            Cast(outRow, oAcc, RoundMode::CAST_RINT, halfH * t.headSize);
            SetFlag<HardEvent::V_MTE3>(evVMte3);
            WaitFlag<HardEvent::V_MTE3>(evVMte3);
            DataCopy(outGm[qBase * t.headSize], outRow, halfH * t.headSize);
            SetFlag<HardEvent::MTE3_V>(evMte3V);
            WaitFlag<HardEvent::MTE3_V>(evMte3V);
            SetFlag<HardEvent::MTE3_S>(evMte3S);
            WaitFlag<HardEvent::MTE3_S>(evMte3S);
        }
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

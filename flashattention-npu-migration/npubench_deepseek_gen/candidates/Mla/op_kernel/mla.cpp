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
    using BiasTypeF = matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>;

    matmul::Matmul<AType, BTypeT, CTypeF, BiasTypeF, CFG_MDL> mmQkNope;
    matmul::Matmul<AType, BTypeT, CTypeF, BiasTypeF, CFG_MDL> mmQkRope;
    matmul::Matmul<AType, BTypeN, CTypeF, BiasTypeF, CFG_MDL> mmPv;

    REGIST_MATMUL_OBJ(
        &pipe, GetSysWorkSpacePtr(),
        mmQkNope, &t.qkNopeTiling,
        mmQkRope, &t.qkRopeTiling,
        mmPv, &t.pvTiling);

    uint32_t workerIdx = GetBlockIdx();
    uint32_t totalWorkers = t.usedCores * 2U;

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
    auto align512 = [](uint64_t x) { return ((x + 511ULL) / 512ULL) * 512ULL; };
    uint32_t sBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * t.blockSize * sizeof(float)));
    uint32_t pBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * t.blockSize * sizeof(T)));
    uint32_t oBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * t.headSize * sizeof(float)));

    GM_ADDR userWs = GetUserWorkspace(workspace);
    GM_ADDR myWs = userWs + static_cast<uint64_t>(workerIdx) * t.workerWsBytes;
    GlobalTensor<float> sNopeWs, sRopeWs, oTileWs, oAccLocalWs;
    GlobalTensor<T> pWs;
    sNopeWs.SetGlobalBuffer((__gm__ float *)myWs, sBytes / sizeof(float));
    sRopeWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes), sBytes / sizeof(float));
    pWs.SetGlobalBuffer((__gm__ T *)(myWs + sBytes * 2U), pBytes / sizeof(T));
    oTileWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes * 2U + pBytes), oBytes / sizeof(float));
    if (t.numSplits == 1U) {
        oAccLocalWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes * 2U + pBytes + oBytes), oBytes / sizeof(float));
    }

    // UB buffers (total ~132.5 KB < 192 KB, supports headChunk up to 128):
    //   oAccRowBuf: 32 * 512 * 4 = 64 KB (32-row burst buffer for oAcc accumulate / normalize / merge)
    //   sharedBuf:  32 * 512 * 4 = 64 KB reused cleanly across non-overlapping phases:
    //     - Softmax (32-row chunk): sNope (16 KB) + sRope (16 KB) + pOut (8 KB) = 40 KB
    //     - O_tile / Split-KV load (32-row burst): oTileRow (64 KB)
    //     - Final store (32-row burst): outRow (32 KB)
    //   vec/work:   4.5 KB (128 floats each)
    constexpr uint32_t kRowStep = 32U;
    constexpr uint32_t kBufBytes = 65536U;  // 64 KB

    TBuf<TPosition::VECCALC> oAccRowBuf, sharedBuf, workBuf;
    TBuf<TPosition::VECCALC> mOldBuf, mNewBuf, mRowBuf, lAccBuf, rowSumBuf, expInBuf, expOutBuf;
    pipe.InitBuffer(oAccRowBuf, kBufBytes);
    pipe.InitBuffer(sharedBuf, kBufBytes);
    pipe.InitBuffer(workBuf, 1024);
    pipe.InitBuffer(mOldBuf, 512);
    pipe.InitBuffer(mNewBuf, 512);
    pipe.InitBuffer(mRowBuf, 512);
    pipe.InitBuffer(lAccBuf, 512);
    pipe.InitBuffer(rowSumBuf, 512);
    pipe.InitBuffer(expInBuf, 512);
    pipe.InitBuffer(expOutBuf, 512);

    LocalTensor<float> oAccRow = oAccRowBuf.Get<float>();
    LocalTensor<float> sharedF = sharedBuf.Get<float>();
    LocalTensor<T> sharedT = sharedBuf.Get<T>();
    LocalTensor<float> sNope = sharedF[0];           // [0..4095]   = 16 KB (32 x 128 float)
    LocalTensor<float> sRope = sharedF[4096];        // [4096..8191]= 16 KB (32 x 128 float)
    LocalTensor<T> pOut = sharedT[16384];            // byte 32768..40959 = 8 KB (32 x 128 half/bf16)
    LocalTensor<float> oTileRow = sharedF[0];        // [0..16383]  = 64 KB (32 x 512 float)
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
    event_t evMte3Mte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_MTE2));
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));

    Duplicate(expIn, 0.0f, 128);
    Duplicate(mRowVec, -1e30f, 128);
    Duplicate(rowSumVec, 0.0f, 128);
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);

    float mNewArr[128];
    float alphaArr[128];
    float mOldTail[32];
    float lAccTail[32];
    float rowSumTail[32];

    uint64_t baseTasks = static_cast<uint64_t>(t.totalQ) * t.headChunks;
    uint64_t totalTasks = baseTasks * t.numSplits;
    uint64_t kvBlockNopeStride = static_cast<uint64_t>(t.blockSize) * t.headSize;
    uint64_t kvBlockRopeStride = static_cast<uint64_t>(t.blockSize) * t.headSizeRope;

    uint64_t splitOStride = static_cast<uint64_t>(t.headChunk) * t.headSize;
    uint64_t splitOBytes = align512(totalTasks * splitOStride * sizeof(float));
    uint64_t splitMLBytes = align512(totalTasks * 128ULL * sizeof(float));
    GM_ADDR splitBase = userWs + t.splitWsOffset;
    GlobalTensor<float> splitOGm, splitMGm, splitLGm;
    if (t.numSplits > 1U) {
        splitOGm.SetGlobalBuffer((__gm__ float *)splitBase, splitOBytes / sizeof(float));
        splitMGm.SetGlobalBuffer((__gm__ float *)(splitBase + splitOBytes), splitMLBytes / sizeof(float));
        splitLGm.SetGlobalBuffer((__gm__ float *)(splitBase + splitOBytes + splitMLBytes), splitMLBytes / sizeof(float));
    }

    // Distribute tasks across ALL 24 AICs first (sub0 of AIC 0..23, then sub1 of AIC 0..23)
    uint32_t balancedIdx = (workerIdx & 1U) * t.usedCores + (workerIdx >> 1U);

    if (workerIdx < totalWorkers) {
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

            // Alias oAccGm directly to splitOGm[taskIdx] when Split-KV is active (zero flush copy!)
            GlobalTensor<float> oAccGm =
                (t.numSplits > 1U) ? splitOGm[taskIdx * splitOStride] : oAccLocalWs;

            Duplicate(mOldVec, -1e30f, 128);
            Duplicate(lAccVec, 0.0f, 128);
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

                // 1. AIC Cube (CFG_MDL): S_nope = Q_nope [curH, 512] @ K_nope^T [512, 128] -> sNopeWs
                mmQkNope.SetTail(curH, t.blockSize, t.headSize);
                mmQkNope.SetTensorA(qNopeSlice);
                mmQkNope.SetTensorB(kNopeBlk, true);
                mmQkNope.IterateAll(sNopeWs);

                // 2. AIC Cube (CFG_MDL): S_rope = Q_rope [curH, 64] @ K_rope^T [64, 128] -> sRopeWs
                mmQkRope.SetTail(curH, t.blockSize, t.headSizeRope);
                mmQkRope.SetTensorA(qRopeSlice);
                mmQkRope.SetTensorB(kRopeBlk, true);
                mmQkRope.IterateAll(sRopeWs);

                // 3. AIV Vector: process Online Softmax in 32-row chunks -> pWs
                for (uint32_t hOff = 0; hOff < curH; hOff += kRowStep) {
                    uint32_t chunkH = (hOff + kRowStep <= curH) ? kRowStep : (curH - hOff);
                    uint32_t chunkElems = chunkH * t.blockSize;

                    DataCopy(sNope, sNopeWs[hOff * t.blockSize], chunkElems);
                    DataCopy(sRope, sRopeWs[hOff * t.blockSize], chunkElems);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);

                    Add(sNope, sNope, sRope, chunkElems);
                    PipeBarrier<PIPE_V>();
                    Muls(sNope, sNope, t.scale, chunkElems);
                    PipeBarrier<PIPE_V>();

                    if (curS == 128U && t.blockSize == 128U) {
                        BinaryRepeatParams foldParams(1, 1, 1, 8, 16, 16);
                        Max(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(chunkH), foldParams);
                        PipeBarrier<PIPE_V>();
                        WholeReduceMax<float>(mRowVec[hOff], sRope, 64, static_cast<int32_t>(chunkH), 1, 1, 8,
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
                        for (uint32_t r = 0; r < chunkH; ++r) {
                            mNewArr[hOff + r] = mNewVec.GetValue(hOff + r);
                            alphaArr[hOff + r] = expOut.GetValue(hOff + r);
                        }

                        for (uint32_t r = 0; r < chunkH; ++r) {
                            Adds(sNope[r * 128U], sNope[r * 128U], -mNewArr[hOff + r], 128U);
                        }
                        PipeBarrier<PIPE_V>();
                        Exp(sNope, sNope, chunkElems);
                        PipeBarrier<PIPE_V>();

                        Add(sRope, sNope, sNope[64], 64, static_cast<uint8_t>(chunkH), foldParams);
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum<float>(rowSumVec[hOff], sRope, 64, static_cast<int32_t>(chunkH), 1, 1, 8);
                        PipeBarrier<PIPE_V>();

                        Mul(lAccVec[hOff], lAccVec[hOff], expOut[hOff], 32);
                        PipeBarrier<PIPE_V>();
                        Add(lAccVec[hOff], lAccVec[hOff], rowSumVec[hOff], 32);
                        PipeBarrier<PIPE_V>();

                        Cast(pOut, sNope, RoundMode::CAST_RINT, chunkElems);
                        PipeBarrier<PIPE_V>();
                    } else {
                        Duplicate(pOut, static_cast<T>(0), chunkElems);
                        SetFlag<HardEvent::V_S>(evVS);
                        WaitFlag<HardEvent::V_S>(evVS);
                        for (uint32_t r = 0; r < chunkH; ++r) {
                            mOldTail[r] = mOldVec.GetValue(hOff + r);
                            lAccTail[r] = lAccVec.GetValue(hOff + r);
                        }

                        for (uint32_t r = 0; r < chunkH; ++r) {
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
                        for (uint32_t r = 0; r < chunkH; ++r) {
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
                    DataCopy(pWs[hOff * t.blockSize], pOut, chunkElems);
                    if (hOff + kRowStep < curH) {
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

                // 4. AIC Cube (CFG_MDL): O_tile = P [curH, 128] @ V [128, 512]
                // On first block of split, write DIRECTLY into oAccGm -> ZERO AIV Step-5 overhead!
                mmPv.SetTail(curH, t.headSize, t.blockSize);
                mmPv.SetTensorA(pWs);
                mmPv.SetTensorB(kNopeBlk, false);
                if (blkIdx == blkStart) {
                    mmPv.IterateAll(oAccGm);
                } else {
                    mmPv.IterateAll(oTileWs);

                    // 5. AIV Vector: 32-row (64 KB) L2-burst accumulate into oAccGm
                    for (uint32_t r0 = 0; r0 < curH; r0 += kRowStep) {
                        uint32_t rCnt = (r0 + kRowStep <= curH) ? kRowStep : (curH - r0);
                        uint32_t rElems = rCnt * t.headSize;
                        DataCopy(oAccRow, oAccGm[r0 * t.headSize], rElems);
                        DataCopy(oTileRow, oTileWs[r0 * t.headSize], rElems);
                        SetFlag<HardEvent::MTE2_V>(evMte2V);
                        WaitFlag<HardEvent::MTE2_V>(evMte2V);
                        for (uint32_t dr = 0; dr < rCnt; ++dr) {
                            Muls(oAccRow[dr * t.headSize], oAccRow[dr * t.headSize], alphaArr[r0 + dr], t.headSize);
                        }
                        PipeBarrier<PIPE_V>();
                        Add(oAccRow, oAccRow, oTileRow, rElems);
                        SetFlag<HardEvent::V_MTE3>(evVMte3);
                        WaitFlag<HardEvent::V_MTE3>(evVMte3);
                        DataCopy(oAccGm[r0 * t.headSize], oAccRow, rElems);
                        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                        SetFlag<HardEvent::V_MTE2>(evVMte2);
                        WaitFlag<HardEvent::V_MTE2>(evVMte2);
                    }
                    SetFlag<HardEvent::MTE3_S>(evMte3S);
                    WaitFlag<HardEvent::MTE3_S>(evMte3S);
                }
            }

            if (t.numSplits == 1U) {
                // 6a. Single-split: read oAccGm in 32-row (64 KB) bursts, normalize, cast, store outGm
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r0 = 0; r0 < curH; r0 += kRowStep) {
                    uint32_t rCnt = (r0 + kRowStep <= curH) ? kRowStep : (curH - r0);
                    uint32_t rElems = rCnt * t.headSize;
                    DataCopy(oAccRow, oAccGm[r0 * t.headSize], rElems);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);
                    for (uint32_t dr = 0; dr < rCnt; ++dr) {
                        float lVal = lAccVec.GetValue(r0 + dr);
                        float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
                        Muls(oAccRow[dr * t.headSize], oAccRow[dr * t.headSize], invL, t.headSize);
                    }
                    PipeBarrier<PIPE_V>();
                    Cast(outRow, oAccRow, RoundMode::CAST_RINT, rElems);
                    SetFlag<HardEvent::V_MTE3>(evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(evVMte3);
                    DataCopy(outGm[(qBase + r0) * t.headSize], outRow, rElems);
                    SetFlag<HardEvent::MTE3_V>(evMte3V);
                    WaitFlag<HardEvent::MTE3_V>(evMte3V);
                    SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                    WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }
                SetFlag<HardEvent::MTE3_S>(evMte3S);
                WaitFlag<HardEvent::MTE3_S>(evMte3S);
            } else {
                // 6b. Multi-split: oAcc is ALREADY in splitOGm[taskIdx]! Only flush mOld & lAcc (1 KB)!
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(splitMGm[taskIdx * 128ULL], mOldVec, 128);
                DataCopy(splitLGm[taskIdx * 128ULL], lAccVec, 128);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_S>(evMte3S);
                WaitFlag<HardEvent::MTE3_S>(evMte3S);
            }
        }
    }

    // Phase B: Parallel 32-row Split-KV merge across all 48 AIV workers (64 KB 1-shot bursts!)
    if (t.numSplits > 1U) {
        SyncAll<true>();
        if (workerIdx < totalWorkers) {
            uint32_t chunksPerHeadChunk = (t.headChunk + kRowStep - 1U) / kRowStep;
            uint64_t totalMergeTasks = baseTasks * chunksPerHeadChunk;
            for (uint64_t mIdx = workerIdx; mIdx < totalMergeTasks; mIdx += totalWorkers) {
                uint64_t baseIdx = mIdx / chunksPerHeadChunk;
                uint32_t chunkId = static_cast<uint32_t>(mIdx % chunksPerHeadChunk);
                uint32_t qTok = static_cast<uint32_t>(baseIdx / t.headChunks);
                uint32_t hcIdx = static_cast<uint32_t>(baseIdx % t.headChunks);
                uint32_t hStart = hcIdx * t.headChunk;
                uint32_t curH = (hStart + t.headChunk <= t.numHeads) ? t.headChunk : (t.numHeads - hStart);
                uint32_t hOff = chunkId * kRowStep;
                if (hOff >= curH) {
                    continue;
                }
                uint32_t chunkH = (hOff + kRowStep <= curH) ? kRowStep : (curH - hOff);
                uint32_t chunkElems = chunkH * t.headSize;
                uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart + hOff;

                // Pass 1: find global max m_global[0..31] across splits
                Duplicate(mOldVec, -1e30f, 32);
                Duplicate(lAccVec, 0.0f, 32);
                PipeBarrier<PIPE_V>();
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    uint64_t splitTaskIdx = baseIdx * t.numSplits + s;
                    DataCopy(mNewVec, splitMGm[splitTaskIdx * 128ULL + hOff], 32);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);
                    Max(mOldVec, mOldVec, mNewVec, 32);
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }

                // Pass 2: 1-shot 64 KB burst load of splitOGm and rescale-accumulate into oAccRow
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    uint64_t splitTaskIdx = baseIdx * t.numSplits + s;
                    DataCopy(mNewVec, splitMGm[splitTaskIdx * 128ULL + hOff], 32);
                    DataCopy(rowSumVec, splitLGm[splitTaskIdx * 128ULL + hOff], 32);
                    DataCopy(oTileRow, splitOGm[splitTaskIdx * splitOStride + hOff * t.headSize], chunkElems);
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
                    for (uint32_t r = 0; r < chunkH; ++r) {
                        float w = expOut.GetValue(r);
                        Muls(oTileRow[r * t.headSize], oTileRow[r * t.headSize], w, t.headSize);
                    }
                    PipeBarrier<PIPE_V>();
                    if (s == 0U) {
                        Adds(oAccRow, oTileRow, 0.0f, chunkElems);
                    } else {
                        Add(oAccRow, oAccRow, oTileRow, chunkElems);
                    }
                    SetFlag<HardEvent::V_MTE2>(evVMte2);
                    WaitFlag<HardEvent::V_MTE2>(evVMte2);
                }

                // Normalize by 1 / lAcc, cast FP32 -> T, and 1-shot 32 KB burst store to outGm
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);
                for (uint32_t r = 0; r < chunkH; ++r) {
                    float lVal = lAccVec.GetValue(r);
                    float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
                    Muls(oAccRow[r * t.headSize], oAccRow[r * t.headSize], invL, t.headSize);
                }
                PipeBarrier<PIPE_V>();
                Cast(outRow, oAccRow, RoundMode::CAST_RINT, chunkElems);
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(outGm[qBase * t.headSize], outRow, chunkElems);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::MTE3_S>(evMte3S);
                WaitFlag<HardEvent::MTE3_S>(evMte3S);
            }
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

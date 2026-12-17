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

    // Per-worker L2-resident relay workspace slices (row stride = maxTileS: up to 512!)
    auto align512 = [](uint64_t x) { return ((x + 511ULL) / 512ULL) * 512ULL; };
    uint32_t sStride = t.maxTileS;
    uint32_t sBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * sStride * sizeof(float)));
    uint32_t pBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * sStride * sizeof(T)));
    uint32_t oBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(t.headChunk) * t.headSize * sizeof(float)));

    GM_ADDR userWs = GetUserWorkspace(workspace);
    GM_ADDR myWs = userWs + static_cast<uint64_t>(workerIdx) * t.workerWsBytes;
    GlobalTensor<float> sWs, oTileWs, oAccLocalWs;
    GlobalTensor<T> pWs;
    sWs.SetGlobalBuffer((__gm__ float *)myWs, sBytes / sizeof(float));
    pWs.SetGlobalBuffer((__gm__ T *)(myWs + sBytes), pBytes / sizeof(T));
    oTileWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes + pBytes), oBytes / sizeof(float));
    if (t.numSplits == 1U) {
        oAccLocalWs.SetGlobalBuffer((__gm__ float *)(myWs + sBytes + pBytes + oBytes), oBytes / sizeof(float));
    }

    // UB buffers (total ~164.5 KB < 192 KB, supports headChunk=128 & maxTileS=768 at smStep=32!):
    //   bufA (96 KB):
    //     - Softmax: sBuf (32x768x4 = 96KB, 32x512x4 = 64KB, 32x256x4 = 32KB, 64x128x4 = 32KB)
    //     - O_acc accumulate / normalize / merge: oAccRow (32 x 512 x 4 = 64 KB)
    //   bufB (64 KB):
    //     - Softmax: pOut [bytes 0..49151] (32x768x2 = 48KB) + sFold [bytes 49152..65535] (16KB)
    //                (for tail curS < 128, sStride==128 so pOut <= 16KB and sTailWork [bytes 32768..65535] = 32KB)
    //     - O_tile / Split-KV load: oTileRow (32 x 512 x 4 = 64 KB)
    //     - Final store: outRow (32 x 512 x 2 = 32 KB)
    //   vec/work: 4.5 KB (128 floats each)
    constexpr uint32_t kRowStep = 32U;
    constexpr uint32_t kBufABytes = 98304U;  // 96 KB
    constexpr uint32_t kBufBBytes = 65536U;  // 64 KB
    uint32_t smStep = (sStride >= 256U) ? 32U : 64U;

    TBuf<TPosition::VECCALC> bufA, bufB, workBuf;
    TBuf<TPosition::VECCALC> mOldBuf, mNewBuf, mRowBuf, lAccBuf, rowSumBuf, expInBuf, expOutBuf;
    pipe.InitBuffer(bufA, kBufABytes);
    pipe.InitBuffer(bufB, kBufBBytes);
    pipe.InitBuffer(workBuf, 1024);
    pipe.InitBuffer(mOldBuf, 512);
    pipe.InitBuffer(mNewBuf, 512);
    pipe.InitBuffer(mRowBuf, 512);
    pipe.InitBuffer(lAccBuf, 512);
    pipe.InitBuffer(rowSumBuf, 512);
    pipe.InitBuffer(expInBuf, 512);
    pipe.InitBuffer(expOutBuf, 512);

    LocalTensor<float> bufAF = bufA.Get<float>();
    LocalTensor<float> bufBF = bufB.Get<float>();
    LocalTensor<T> bufBT = bufB.Get<T>();

    // Softmax views (bufA = sBuf 96KB, bufB[0..48KB) = pOut, bufB[48KB..64KB) = sFold 16KB)
    LocalTensor<float> sBuf = bufAF[0];          // up to 96 KB (32 x 768 float)
    LocalTensor<T> pOut = bufBT[0];              // bytes [0..49151]     = up to 48 KB (32 x 768 half/bf16)
    LocalTensor<float> sFold = bufBF[12288];     // bytes [49152..65535] = 16 KB (disjoint from pOut for ALL sStride!)

    // O_acc / O_tile / outRow views (32-row 64 KB bursts)
    LocalTensor<float> oAccRow = bufAF[0];       // 64 KB (32 x 512 float)
    LocalTensor<float> oTileRow = bufBF[0];      // 64 KB (32 x 512 float)
    LocalTensor<T> outRow = bufBT[0];            // 32 KB (32 x 512 half/bf16)

    LocalTensor<float> work = workBuf.Get<float>();
    LocalTensor<float> mOldVec = mOldBuf.Get<float>();
    LocalTensor<float> mNewVec = mNewBuf.Get<float>();
    LocalTensor<float> mRowVec = mRowBuf.Get<float>();
    LocalTensor<float> lAccVec = lAccBuf.Get<float>();
    LocalTensor<float> rowSumVec = rowSumBuf.Get<float>();
    LocalTensor<float> expIn = expInBuf.Get<float>();
    LocalTensor<float> expOut = expOutBuf.Get<float>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evMte2V2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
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
    float mOldTail[64];
    float lAccTail[64];
    float rowSumTail[64];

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

            GlobalTensor<float> oAccGm =
                (t.numSplits > 1U) ? splitOGm[taskIdx * splitOStride] : oAccLocalWs;

            Duplicate(mOldVec, -1e30f, 128);
            Duplicate(lAccVec, 0.0f, 128);
            PipeBarrier<PIPE_V>();

            uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart;
            GlobalTensor<T> qNopeSlice = qNopeGm[qBase * t.headSize];
            GlobalTensor<T> qRopeSlice = qRopeGm[qBase * t.headSizeRope];

            for (uint32_t blkIdx = blkStart; blkIdx < blkEnd;) {
                uint32_t curS = (blkIdx * t.blockSize + t.blockSize <= kLen)
                                    ? t.blockSize
                                    : (kLen - blkIdx * t.blockSize);
                int32_t physBlk = btGm.GetValue(static_cast<uint64_t>(bIdx) * t.maxBlocksPerSeq + blkIdx);

                // Opportunistically fuse up to maxStep (2 or 4) physically adjacent full 128-token KV blocks
                // into one large Cube tile (up to S_tile=512 -> only 2 iterations per split on KV=2048!).
                uint32_t stepBlks = 1U;
                uint32_t tileS = curS;
                uint32_t maxStep = sStride / 128U;
                if (maxStep > 1U && curS == 128U) {
                    while (stepBlks < maxStep && (blkIdx + stepBlks < blkEnd)) {
                        uint32_t nextCurS = ((blkIdx + stepBlks) * t.blockSize + t.blockSize <= kLen)
                                                ? t.blockSize
                                                : (kLen - (blkIdx + stepBlks) * t.blockSize);
                        int32_t nextPhysBlk = btGm.GetValue(
                            static_cast<uint64_t>(bIdx) * t.maxBlocksPerSeq + blkIdx + stepBlks);
                        if (nextCurS == 128U && nextPhysBlk == physBlk + static_cast<int32_t>(stepBlks)) {
                            ++stepBlks;
                        } else {
                            break;
                        }
                    }
                    tileS = stepBlks * 128U;
                }
                uint32_t mmN = (stepBlks > 1U) ? tileS : t.blockSize;

                GlobalTensor<T> kNopeBlk = kvNopeGm[static_cast<uint64_t>(physBlk) * kvBlockNopeStride];
                GlobalTensor<T> kRopeBlk = kvRopeGm[static_cast<uint64_t>(physBlk) * kvBlockRopeStride];

                // 1. AIC Cube (CFG_MDL): S = Q_nope @ K_nope^T -> sWs (row stride = sStride)
                mmQkNope.SetTail(curH, mmN, t.headSize);
                mmQkNope.SetTensorA(qNopeSlice);
                mmQkNope.SetTensorB(kNopeBlk, true);
                mmQkNope.IterateAll(sWs, 0);

                // 2. AIC Cube (CFG_MDL): S += Q_rope @ K_rope^T via FixPipe FP32 AtomicAdd!
                mmQkRope.SetTail(curH, mmN, t.headSizeRope);
                mmQkRope.SetTensorA(qRopeSlice);
                mmQkRope.SetTensorB(kRopeBlk, true);
                mmQkRope.IterateAll(sWs, 1);

                // 3. AIV Vector: Online Softmax -> pWs (row stride = sStride)
                for (uint32_t hOff = 0; hOff < curH; hOff += smStep) {
                    uint32_t chunkH = (hOff + smStep <= curH) ? smStep : (curH - hOff);
                    uint32_t chunkStrideElems = chunkH * sStride;

                    DataCopy(sBuf, sWs[hOff * sStride], chunkStrideElems);
                    SetFlag<HardEvent::MTE2_V>(evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(evMte2V);

                    if (tileS == sStride) {
                        Muls(sBuf, sBuf, t.scale, chunkStrideElems);
                    } else {
                        for (uint32_t r = 0; r < chunkH; ++r) {
                            Muls(sBuf[r * sStride], sBuf[r * sStride], t.scale, tileS);
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    if (tileS >= 128U && (tileS % 128U) == 0U && t.blockSize == 128U) {
                        // Unified vectorized path for tileS = 128, 256, 384, or 512!
                        uint8_t rowRep = static_cast<uint8_t>((sStride * sizeof(float)) / 32U);
                        BinaryRepeatParams pFirst(1, 1, 1, 8, rowRep, rowRep);
                        BinaryRepeatParams pFold(1, 1, 1, 8, 8, rowRep);

                        Max(sFold, sBuf[0], sBuf[64], 64, static_cast<uint8_t>(chunkH), pFirst);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128U; col < tileS; col += 64U) {
                            Max(sFold, sFold, sBuf[col], 64, static_cast<uint8_t>(chunkH), pFold);
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceMax<float>(mRowVec[hOff], sFold, 64, static_cast<int32_t>(chunkH), 1, 1, 8,
                                              ReduceOrder::ORDER_ONLY_VALUE);
                        PipeBarrier<PIPE_V>();

                        Max(mNewVec[hOff], mRowVec[hOff], mOldVec[hOff], smStep);
                        PipeBarrier<PIPE_V>();
                        Sub(expIn[hOff], mOldVec[hOff], mNewVec[hOff], smStep);
                        PipeBarrier<PIPE_V>();
                        Exp(expOut[hOff], expIn[hOff], smStep);
                        PipeBarrier<PIPE_V>();
                        Adds(mOldVec[hOff], mNewVec[hOff], 0.0f, smStep);

                        SetFlag<HardEvent::V_S>(evVS);
                        WaitFlag<HardEvent::V_S>(evVS);
                        for (uint32_t r = 0; r < chunkH; ++r) {
                            mNewArr[hOff + r] = mNewVec.GetValue(hOff + r);
                            alphaArr[hOff + r] = expOut.GetValue(hOff + r);
                        }

                        for (uint32_t r = 0; r < chunkH; ++r) {
                            Adds(sBuf[r * sStride], sBuf[r * sStride], -mNewArr[hOff + r], tileS);
                        }
                        PipeBarrier<PIPE_V>();
                        if (tileS == sStride) {
                            Exp(sBuf, sBuf, chunkStrideElems);
                        } else {
                            for (uint32_t r = 0; r < chunkH; ++r) {
                                Exp(sBuf[r * sStride], sBuf[r * sStride], tileS);
                            }
                        }
                        PipeBarrier<PIPE_V>();

                        Add(sFold, sBuf[0], sBuf[64], 64, static_cast<uint8_t>(chunkH), pFirst);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t col = 128U; col < tileS; col += 64U) {
                            Add(sFold, sFold, sBuf[col], 64, static_cast<uint8_t>(chunkH), pFold);
                            PipeBarrier<PIPE_V>();
                        }
                        WholeReduceSum<float>(rowSumVec[hOff], sFold, 64, static_cast<int32_t>(chunkH), 1, 1, 8);
                        PipeBarrier<PIPE_V>();

                        Mul(lAccVec[hOff], lAccVec[hOff], expOut[hOff], smStep);
                        PipeBarrier<PIPE_V>();
                        Add(lAccVec[hOff], lAccVec[hOff], rowSumVec[hOff], smStep);
                        PipeBarrier<PIPE_V>();

                        if (tileS == sStride) {
                            Cast(pOut, sBuf, RoundMode::CAST_RINT, chunkStrideElems);
                        } else {
                            for (uint32_t r = 0; r < chunkH; ++r) {
                                Cast(pOut[r * sStride], sBuf[r * sStride], RoundMode::CAST_RINT, tileS);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    } else {
                        // Partial tail block (tileS < 128)
                        Duplicate(pOut, static_cast<T>(0), chunkStrideElems);
                        SetFlag<HardEvent::V_S>(evVS);
                        WaitFlag<HardEvent::V_S>(evVS);
                        for (uint32_t r = 0; r < chunkH; ++r) {
                            mOldTail[r] = mOldVec.GetValue(hOff + r);
                            lAccTail[r] = lAccVec.GetValue(hOff + r);
                        }

                        for (uint32_t r = 0; r < chunkH; ++r) {
                            LocalTensor<float> sRow = sBuf[r * sStride];
                            ReduceMax(work, sRow, sFold, tileS, false);
                            SetFlag<HardEvent::V_S>(evVS);
                            WaitFlag<HardEvent::V_S>(evVS);
                            float rowMax = work.GetValue(0);
                            float mNew = (rowMax > mOldTail[r]) ? rowMax : mOldTail[r];

                            expIn.SetValue(hOff + r, mOldTail[r] - mNew);
                            mOldTail[r] = mNew;

                            Adds(sRow, sRow, -mNew, tileS);
                            PipeBarrier<PIPE_V>();
                            Exp(sRow, sRow, tileS);
                            PipeBarrier<PIPE_V>();
                            ReduceSum(work, sRow, sFold, tileS);
                            SetFlag<HardEvent::V_S>(evVS);
                            WaitFlag<HardEvent::V_S>(evVS);
                            rowSumTail[r] = work.GetValue(0);

                            Cast(pOut[r * sStride], sRow, RoundMode::CAST_RINT, tileS);
                            PipeBarrier<PIPE_V>();
                        }

                        SetFlag<HardEvent::S_V>(evSV);
                        WaitFlag<HardEvent::S_V>(evSV);
                        Exp(expOut[hOff], expIn[hOff], smStep);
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
                    DataCopy(pWs[hOff * sStride], pOut, chunkStrideElems);
                    if (hOff + smStep < curH) {
                        SetFlag<HardEvent::MTE3_V>(evMte3V);
                        WaitFlag<HardEvent::MTE3_V>(evMte3V);
                        SetFlag<HardEvent::V_MTE2>(evVMte2);
                        WaitFlag<HardEvent::V_MTE2>(evVMte2);
                    }
                }
                SetFlag<HardEvent::MTE3_S>(evMte3S);
                WaitFlag<HardEvent::MTE3_S>(evMte3S);
                SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);

                // 4. AIC Cube (CFG_MDL): O_tile = P [curH, mmN] @ V [mmN, 512]
                mmPv.SetTail(curH, t.headSize, mmN);
                mmPv.SetTensorA(pWs);
                mmPv.SetTensorB(kNopeBlk, false);
                if (blkIdx == blkStart) {
                    mmPv.IterateAll(oAccGm, 0);
                } else {
                    mmPv.IterateAll(oTileWs, 0);

                    // 5. AIV Vector: 32-row (64 KB) bursts with overlapped Muls(oAccRow) & DataCopy(oTileRow)!
                    for (uint32_t r0 = 0; r0 < curH; r0 += kRowStep) {
                        uint32_t rCnt = (r0 + kRowStep <= curH) ? kRowStep : (curH - r0);
                        uint32_t rElems = rCnt * t.headSize;
                        DataCopy(oAccRow, oAccGm[r0 * t.headSize], rElems);
                        SetFlag<HardEvent::MTE2_V>(evMte2V);
                        DataCopy(oTileRow, oTileWs[r0 * t.headSize], rElems);
                        SetFlag<HardEvent::MTE2_V>(evMte2V2);

                        WaitFlag<HardEvent::MTE2_V>(evMte2V);
                        for (uint32_t dr = 0; dr < rCnt; ++dr) {
                            Muls(oAccRow[dr * t.headSize], oAccRow[dr * t.headSize], alphaArr[r0 + dr], t.headSize);
                        }
                        PipeBarrier<PIPE_V>();
                        WaitFlag<HardEvent::MTE2_V>(evMte2V2);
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
                blkIdx += stepBlks;
            }

            if (t.numSplits == 1U) {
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

    // Phase B: Parallel 16-row double-buffered Split-KV merge across all 48 AIV workers!
    // 16x8 = 128 merge tasks across 48 AIVs -> max 48 rows/AIV (-25% vs 64 rows/AIV), and
    // double-buffered 32 KB oTile[2] overlaps L2 MTE2 loads 100% with Vector Muls+Add!
    if (t.numSplits > 1U) {
        SyncAll<true>();
        if (workerIdx < totalWorkers) {
            constexpr uint32_t kMergeStep = 16U;
            // bufA[0..32KB) = oMergeAcc (16x512 float), bufA[32KB..48KB) = outMerge (16x512 T)
            // bufB[0..32KB) = oTilePing (16x512 float), bufB[32KB..64KB) = oTilePong (16x512 float)
            LocalTensor<float> oMergeAcc = bufAF[0];
            LocalTensor<T> outMerge = bufA.Get<T>()[16384];
            LocalTensor<float> oTilePing = bufBF[0];
            LocalTensor<float> oTilePong = bufBF[8192];
            event_t evMte2VPing = evMte2V;
            event_t evMte2VPong = evMte2V2;

            uint32_t chunksPerHeadChunk = (t.headChunk + kMergeStep - 1U) / kMergeStep;
            uint64_t totalMergeTasks = baseTasks * chunksPerHeadChunk;
            for (uint64_t mIdx = workerIdx; mIdx < totalMergeTasks; mIdx += totalWorkers) {
                uint64_t baseIdx = mIdx / chunksPerHeadChunk;
                uint32_t chunkId = static_cast<uint32_t>(mIdx % chunksPerHeadChunk);
                uint32_t qTok = static_cast<uint32_t>(baseIdx / t.headChunks);
                uint32_t hcIdx = static_cast<uint32_t>(baseIdx % t.headChunks);
                uint32_t hStart = hcIdx * t.headChunk;
                uint32_t curH = (hStart + t.headChunk <= t.numHeads) ? t.headChunk : (t.numHeads - hStart);
                uint32_t hOff = chunkId * kMergeStep;
                if (hOff >= curH) {
                    continue;
                }
                uint32_t chunkH = (hOff + kMergeStep <= curH) ? kMergeStep : (curH - hOff);
                uint32_t chunkElems = chunkH * t.headSize;
                uint64_t qBase = static_cast<uint64_t>(qTok) * t.numHeads + hStart + hOff;

                // Pass 1: batch-load m_s[0..15] and l_s[0..15] for ALL splits (numSplits <= 4 -> 64 floats!)
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    uint64_t splitTaskIdx = baseIdx * t.numSplits + s;
                    DataCopy(mNewVec[s * 16U], splitMGm[splitTaskIdx * 128ULL + hOff], 16);
                    DataCopy(rowSumVec[s * 16U], splitLGm[splitTaskIdx * 128ULL + hOff], 16);
                }
                SetFlag<HardEvent::MTE2_V>(evMte2VPing);
                WaitFlag<HardEvent::MTE2_V>(evMte2VPing);

                // Compute global max mOldVec[0..15] across all splits in UB
                Adds(mOldVec, mNewVec, 0.0f, 16);
                PipeBarrier<PIPE_V>();
                for (uint32_t s = 1U; s < t.numSplits; ++s) {
                    Max(mOldVec, mOldVec, mNewVec[s * 16U], 16);
                    PipeBarrier<PIPE_V>();
                }

                // Compute weights w_s = exp(m_s - mGlobal) and total lAccVec[0..15] in UB
                Duplicate(lAccVec, 0.0f, 16);
                PipeBarrier<PIPE_V>();
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    Sub(expIn[s * 16U], mNewVec[s * 16U], mOldVec, 16);
                }
                PipeBarrier<PIPE_V>();
                Exp(expOut, expIn, t.numSplits * 16U);
                PipeBarrier<PIPE_V>();
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    Mul(rowSumVec[s * 16U], rowSumVec[s * 16U], expOut[s * 16U], 16);
                    PipeBarrier<PIPE_V>();
                    Add(lAccVec, lAccVec, rowSumVec[s * 16U], 16);
                    PipeBarrier<PIPE_V>();
                }
                SetFlag<HardEvent::V_S>(evVS);
                WaitFlag<HardEvent::V_S>(evVS);

                // Pre-issue split 0 load into Ping buffer
                DataCopy(oTilePing, splitOGm[(baseIdx * t.numSplits) * splitOStride + hOff * t.headSize], chunkElems);
                SetFlag<HardEvent::MTE2_V>(evMte2VPing);

                // Pass 2: double-buffered overlapped L2 load + Vector rescale & accumulate
                for (uint32_t s = 0; s < t.numSplits; ++s) {
                    bool isPing = ((s & 1U) == 0U);
                    LocalTensor<float> curBuf = isPing ? oTilePing : oTilePong;
                    event_t curEv = isPing ? evMte2VPing : evMte2VPong;

                    // Prefetch next split into opposite buffer while processing curBuf!
                    if (s + 1U < t.numSplits) {
                        LocalTensor<float> nxtBuf = isPing ? oTilePong : oTilePing;
                        event_t nxtEv = isPing ? evMte2VPong : evMte2VPing;
                        uint64_t nxtTaskIdx = baseIdx * t.numSplits + s + 1U;
                        DataCopy(nxtBuf, splitOGm[nxtTaskIdx * splitOStride + hOff * t.headSize], chunkElems);
                        SetFlag<HardEvent::MTE2_V>(nxtEv);
                    }

                    WaitFlag<HardEvent::MTE2_V>(curEv);
                    for (uint32_t r = 0; r < chunkH; ++r) {
                        float w = expOut.GetValue(s * 16U + r);
                        Muls(curBuf[r * t.headSize], curBuf[r * t.headSize], w, t.headSize);
                    }
                    PipeBarrier<PIPE_V>();
                    if (s == 0U) {
                        Adds(oMergeAcc, curBuf, 0.0f, chunkElems);
                    } else {
                        Add(oMergeAcc, oMergeAcc, curBuf, chunkElems);
                    }
                    if (s + 2U < t.numSplits) {
                        SetFlag<HardEvent::V_MTE2>(evVMte2);
                        WaitFlag<HardEvent::V_MTE2>(evVMte2);
                    }
                }

                // Normalize by 1 / lAcc, cast FP32 -> T, and 1-shot 16 KB burst store to outGm
                for (uint32_t r = 0; r < chunkH; ++r) {
                    float lVal = lAccVec.GetValue(r);
                    float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
                    Muls(oMergeAcc[r * t.headSize], oMergeAcc[r * t.headSize], invL, t.headSize);
                }
                PipeBarrier<PIPE_V>();
                Cast(outMerge, oMergeAcc, RoundMode::CAST_RINT, chunkElems);
                SetFlag<HardEvent::V_MTE3>(evVMte3);
                WaitFlag<HardEvent::V_MTE3>(evVMte3);
                DataCopy(outGm[qBase * t.headSize], outMerge, chunkElems);
                SetFlag<HardEvent::MTE3_V>(evMte3V);
                WaitFlag<HardEvent::MTE3_V>(evMte3V);
                SetFlag<HardEvent::V_MTE2>(evVMte2);
                WaitFlag<HardEvent::V_MTE2>(evVMte2);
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

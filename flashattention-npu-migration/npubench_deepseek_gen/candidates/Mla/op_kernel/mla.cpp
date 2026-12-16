#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class MlaKernel {
public:
    __aicore__ inline MlaKernel() {}

    __aicore__ inline void Init(GM_ADDR queryNope, GM_ADDR queryRope,
                                GM_ADDR kvNopeCache, GM_ADDR kvRopeCache,
                                GM_ADDR blockTables, GM_ADDR out,
                                const MlaTilingData &t)
    {
        t_ = t;
        uint64_t qNopeElems = static_cast<uint64_t>(t_.totalQ) * t_.numHeads * t_.headSize;
        uint64_t qRopeElems = static_cast<uint64_t>(t_.totalQ) * t_.numHeads * t_.headSizeRope;
        uint64_t kvNopeElems = static_cast<uint64_t>(t_.numBlocks) * t_.blockSize * t_.kvHeads * t_.headSize;
        uint64_t kvRopeElems = static_cast<uint64_t>(t_.numBlocks) * t_.blockSize * t_.kvHeads * t_.headSizeRope;

        qNopeGm_.SetGlobalBuffer((__gm__ T *)queryNope, qNopeElems);
        qRopeGm_.SetGlobalBuffer((__gm__ T *)queryRope, qRopeElems);
        kvNopeGm_.SetGlobalBuffer((__gm__ T *)kvNopeCache, kvNopeElems);
        kvRopeGm_.SetGlobalBuffer((__gm__ T *)kvRopeCache, kvRopeElems);
        btGm_.SetGlobalBuffer((__gm__ int32_t *)blockTables, static_cast<uint64_t>(t_.batch) * t_.maxBlocksPerSeq);
        outGm_.SetGlobalBuffer((__gm__ T *)out, qNopeElems);

        uint32_t nopeAligned = ((t_.headSize + 15) / 16) * 16;
        uint32_t ropeAligned = ((t_.headSizeRope + 15) / 16) * 16;

        pipe_.InitBuffer(rawNopeBuf_, nopeAligned * sizeof(T));
        pipe_.InitBuffer(rawRopeBuf_, ropeAligned * sizeof(T));
        pipe_.InitBuffer(qNopeFp32Buf_, nopeAligned * sizeof(float));
        pipe_.InitBuffer(qRopeFp32Buf_, ropeAligned * sizeof(float));
        pipe_.InitBuffer(kNopeFp32Buf_, nopeAligned * sizeof(float));
        pipe_.InitBuffer(kRopeFp32Buf_, ropeAligned * sizeof(float));
        pipe_.InitBuffer(oAccBuf_, nopeAligned * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, nopeAligned * sizeof(float));
        pipe_.InitBuffer(workBuf_, nopeAligned * sizeof(float));
        pipe_.InitBuffer(expInBuf_, 32);
        pipe_.InitBuffer(expOutBuf_, 32);
    }

    __aicore__ inline void LoadToFp32(const GlobalTensor<T> &gm, uint64_t offset, uint32_t count,
                                      TBuf<TPosition::VECCALC> &rawBuf, LocalTensor<float> &dstFp32)
    {
        LocalTensor<T> raw = rawBuf.Get<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(raw, gm[offset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
        Cast(dstFp32, raw, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        uint64_t totalTasks = static_cast<uint64_t>(t_.totalQ) * t_.numHeads;
        uint32_t groupSize = t_.numHeads / t_.kvHeads;

        LocalTensor<float> qNope = qNopeFp32Buf_.Get<float>();
        LocalTensor<float> qRope = qRopeFp32Buf_.Get<float>();
        LocalTensor<float> kNope = kNopeFp32Buf_.Get<float>();
        LocalTensor<float> kRope = kRopeFp32Buf_.Get<float>();
        LocalTensor<float> oAcc = oAccBuf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<float> work = workBuf_.Get<float>();
        LocalTensor<float> expIn = expInBuf_.Get<float>();
        LocalTensor<float> expOut = expOutBuf_.Get<float>();
        LocalTensor<T> rawOut = rawNopeBuf_.Get<T>();

        for (uint64_t taskIdx = coreIdx; taskIdx < totalTasks; taskIdx += t_.usedCores) {
            uint32_t qTok = static_cast<uint32_t>(taskIdx / t_.numHeads);
            uint32_t headIdx = static_cast<uint32_t>(taskIdx % t_.numHeads);
            uint32_t kvHeadIdx = headIdx / groupSize;

            // Locate batch index for this query token
            uint32_t bIdx = 0;
            for (uint32_t b = 0; b < t_.batch; ++b) {
                if (qTok >= t_.cuQSeqLens[b] && qTok < t_.cuQSeqLens[b] + t_.qSeqLens[b]) {
                    bIdx = b;
                    break;
                }
            }
            uint32_t kLen = t_.kSeqLens[bIdx];

            // Load Q_nope and Q_rope once
            uint64_t qBaseIdx = static_cast<uint64_t>(qTok) * t_.numHeads + headIdx;
            LoadToFp32(qNopeGm_, qBaseIdx * t_.headSize, t_.headSize, rawNopeBuf_, qNope);
            LoadToFp32(qRopeGm_, qBaseIdx * t_.headSizeRope, t_.headSizeRope, rawRopeBuf_, qRope);

            Duplicate(oAcc, 0.0f, t_.headSize);
            PipeBarrier<PIPE_V>();
            float mOld = -1e30f;
            float lAcc = 0.0f;

            for (uint32_t j = 0; j < kLen; ++j) {
                uint32_t blkIdx = j / t_.blockSize;
                uint32_t blkOff = j % t_.blockSize;
                int32_t physBlk = btGm_.GetValue(static_cast<uint64_t>(bIdx) * t_.maxBlocksPerSeq + blkIdx);
                uint64_t kvSlot = (static_cast<uint64_t>(physBlk) * t_.blockSize + blkOff) * t_.kvHeads + kvHeadIdx;

                LoadToFp32(kvNopeGm_, kvSlot * t_.headSize, t_.headSize, rawNopeBuf_, kNope);
                LoadToFp32(kvRopeGm_, kvSlot * t_.headSizeRope, t_.headSizeRope, rawRopeBuf_, kRope);

                // Dot product: q_nope . k_nope + q_rope . k_rope
                Mul(tmp, qNope, kNope, t_.headSize);
                PipeBarrier<PIPE_V>();
                ReduceSum(tmp, tmp, work, t_.headSize);
                PipeBarrier<PIPE_ALL>();
                float dotNope = tmp.GetValue(0);

                Mul(tmp, qRope, kRope, t_.headSizeRope);
                PipeBarrier<PIPE_V>();
                ReduceSum(tmp, tmp, work, t_.headSizeRope);
                PipeBarrier<PIPE_ALL>();
                float dotRope = tmp.GetValue(0);

                float score = (dotNope + dotRope) * t_.scale;
                float mNew = (score > mOld) ? score : mOld;

                expIn.SetValue(0, mOld - mNew);
                expIn.SetValue(1, score - mNew);
                PipeBarrier<PIPE_ALL>();
                Exp(expOut, expIn, 8);
                PipeBarrier<PIPE_ALL>();
                float alpha = expOut.GetValue(0);
                float p = expOut.GetValue(1);

                Muls(oAcc, oAcc, alpha, t_.headSize);
                PipeBarrier<PIPE_V>();
                Axpy(oAcc, kNope, p, t_.headSize);
                PipeBarrier<PIPE_V>();

                lAcc = lAcc * alpha + p;
                mOld = mNew;
            }

            float invL = (lAcc > 0.0f) ? (1.0f / lAcc) : 0.0f;
            Muls(oAcc, oAcc, invL, t_.headSize);
            PipeBarrier<PIPE_V>();
            Cast(rawOut, oAcc, RoundMode::CAST_RINT, t_.headSize);
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams outParams{1, static_cast<uint32_t>(t_.headSize * sizeof(T)), 0, 0, 0};
            DataCopyPad(outGm_[qBaseIdx * t_.headSize], rawOut, outParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    MlaTilingData t_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> rawNopeBuf_, rawRopeBuf_, qNopeFp32Buf_, qRopeFp32Buf_;
    TBuf<TPosition::VECCALC> kNopeFp32Buf_, kRopeFp32Buf_, oAccBuf_, tmpBuf_, workBuf_;
    TBuf<TPosition::VECCALC> expInBuf_, expOutBuf_;
    GlobalTensor<T> qNopeGm_, qRopeGm_, kvNopeGm_, kvRopeGm_, outGm_;
    GlobalTensor<int32_t> btGm_;
};

extern "C" __global__ __aicore__ void mla(
    GM_ADDR query_nope, GM_ADDR query_rope, GM_ADDR kv_nope_cache,
    GM_ADDR kv_rope_cache, GM_ADDR block_tables, GM_ADDR out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= tilingData.usedCores) {
        return;
    }
    if (tilingData.dtypeCode == 0) {
        MlaKernel<half> op;
        op.Init(query_nope, query_rope, kv_nope_cache, kv_rope_cache, block_tables, out, tilingData);
        op.Process();
    } else {
        MlaKernel<bfloat16_t> op;
        op.Init(query_nope, query_rope, kv_nope_cache, kv_rope_cache, block_tables, out, tilingData);
        op.Process();
    }
}

#include "kernel_operator.h"

using namespace AscendC;

template <typename T>
class SwiGluKernel {
public:
    __aicore__ inline SwiGluKernel() {}

    __aicore__ inline void Init(GM_ADDR inputGm, GM_ADDR outputGm, const SwiGluTilingData &t)
    {
        outer_ = t.outer;
        blockLen_ = t.blockLen;
        tilesPerOuter_ = t.tilesPerOuter;
        tileLen_ = t.tileLen;
        usedCores_ = t.usedCores;

        uint64_t totalTiles = outer_ * tilesPerOuter_;
        uint32_t coreIdx = GetBlockIdx();
        uint64_t perCore = totalTiles / usedCores_;
        uint64_t rem = totalTiles % usedCores_;
        startTile_ = coreIdx * perCore + (coreIdx < rem ? coreIdx : rem);
        endTile_ = startTile_ + perCore + (coreIdx < rem ? 1 : 0);

        xGm_.SetGlobalBuffer((__gm__ T *)inputGm, outer_ * 2 * blockLen_);
        yGm_.SetGlobalBuffer((__gm__ T *)outputGm, outer_ * blockLen_);

        pipe_.InitBuffer(in1Buf_, tileLen_ * sizeof(T));
        pipe_.InitBuffer(in2Buf_, tileLen_ * sizeof(T));
        pipe_.InitBuffer(x1Fp32Buf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(x2Fp32Buf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(outBuf_, tileLen_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<T> in1 = in1Buf_.Get<T>();
        LocalTensor<T> in2 = in2Buf_.Get<T>();
        LocalTensor<float> x1 = x1Fp32Buf_.Get<float>();
        LocalTensor<float> x2 = x2Fp32Buf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();
        LocalTensor<T> out = outBuf_.Get<T>();

        for (uint64_t tileIdx = startTile_; tileIdx < endTile_; ++tileIdx) {
            uint64_t o = tileIdx / tilesPerOuter_;
            uint64_t tInOuter = tileIdx % tilesPerOuter_;
            uint64_t col = tInOuter * tileLen_;
            uint32_t cur = (col + tileLen_ <= blockLen_) ? tileLen_ : static_cast<uint32_t>(blockLen_ - col);

            uint64_t x1Off = o * (2 * blockLen_) + col;
            uint64_t x2Off = x1Off + blockLen_;
            uint64_t yOff = o * blockLen_ + col;

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(cur * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(in1, xGm_[x1Off], copyParams, padParams);
            DataCopyPad(in2, xGm_[x2Off], copyParams, padParams);
            PipeBarrier<PIPE_ALL>();

            if constexpr (std::is_same<T, float>::value) {
                Adds(x1, in1.template ReinterpretCast<float>(), 0.0f, cur);
                Adds(x2, in2.template ReinterpretCast<float>(), 0.0f, cur);
            } else {
                Cast(x1, in1, RoundMode::CAST_NONE, cur);
                Cast(x2, in2, RoundMode::CAST_NONE, cur);
            }
            PipeBarrier<PIPE_V>();

            // silu(x1) * x2 = (x1 / (1 + exp(-x1))) * x2
            Muls(tmp, x1, -1.0f, cur);
            PipeBarrier<PIPE_V>();
            Exp(tmp, tmp, cur);
            PipeBarrier<PIPE_V>();
            Adds(tmp, tmp, 1.0f, cur);
            PipeBarrier<PIPE_V>();
            Div(tmp, x1, tmp, cur);
            PipeBarrier<PIPE_V>();
            Mul(tmp, tmp, x2, cur);
            PipeBarrier<PIPE_V>();

            if constexpr (std::is_same<T, float>::value) {
                Adds(out.template ReinterpretCast<float>(), tmp, 0.0f, cur);
            } else {
                Cast(out, tmp, RoundMode::CAST_RINT, cur);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyPad(yGm_[yOff], out, copyParams);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> in1Buf_, in2Buf_, x1Fp32Buf_, x2Fp32Buf_, tmpBuf_, outBuf_;
    GlobalTensor<T> xGm_, yGm_;
    uint64_t outer_{0}, blockLen_{0}, startTile_{0}, endTile_{0};
    uint32_t tilesPerOuter_{0}, tileLen_{0}, usedCores_{1};
};

extern "C" __global__ __aicore__ void swi_glu(
    GM_ADDR input_gm, GM_ADDR output_gm, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= tilingData.usedCores) {
        return;
    }
    if (tilingData.dtypeCode == 0) {
        SwiGluKernel<half> op;
        op.Init(input_gm, output_gm, tilingData);
        op.Process();
    } else if (tilingData.dtypeCode == 1) {
        SwiGluKernel<bfloat16_t> op;
        op.Init(input_gm, output_gm, tilingData);
        op.Process();
    } else {
        SwiGluKernel<float> op;
        op.Init(input_gm, output_gm, tilingData);
        op.Process();
    }
}

#include "kernel_operator.h"

using namespace AscendC;

template <typename XT, typename GT>
class RmsNormKernel {
public:
    __aicore__ inline RmsNormKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd,
                                uint32_t numRows, uint32_t rowLen, float epsilon, float invRowLen,
                                uint32_t tileLen, uint32_t usedCores)
    {
        numRows_ = numRows;
        rowLen_ = rowLen;
        epsilon_ = epsilon;
        invRowLen_ = invRowLen;
        tileLen_ = tileLen;
        usedCores_ = usedCores;

        uint32_t coreIdx = GetBlockIdx();
        uint32_t rowsPerCore = numRows_ / usedCores_;
        uint32_t rem = numRows_ % usedCores_;
        startRow_ = coreIdx * rowsPerCore + (coreIdx < rem ? coreIdx : rem);
        endRow_ = startRow_ + rowsPerCore + (coreIdx < rem ? 1 : 0);

        xGm_.SetGlobalBuffer((__gm__ XT *)x, static_cast<uint64_t>(numRows_) * rowLen_);
        gammaGm_.SetGlobalBuffer((__gm__ GT *)gamma, rowLen_);
        yGm_.SetGlobalBuffer((__gm__ XT *)y, static_cast<uint64_t>(numRows_) * rowLen_);
        rstdGm_.SetGlobalBuffer((__gm__ float *)rstd, numRows_);

        pipe_.InitBuffer(xInBuf_, tileLen_ * sizeof(XT));
        pipe_.InitBuffer(gInBuf_, tileLen_ * sizeof(GT));
        pipe_.InitBuffer(xFp32Buf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(gFp32Buf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(tmpBuf_, tileLen_ * sizeof(float));
        pipe_.InitBuffer(yOutBuf_, tileLen_ * sizeof(XT));
    }

    __aicore__ inline void LoadToFp32X(const GlobalTensor<XT> &src, uint64_t offset, uint32_t count,
                                       LocalTensor<float> &dstFp32)
    {
        LocalTensor<XT> raw = xInBuf_.Get<XT>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(XT)), 0, 0, 0};
        DataCopyPadExtParams<XT> padParams{false, 0, 0, 0};
        DataCopyPad(raw, src[offset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same<XT, float>::value) {
            Adds(dstFp32, raw.template ReinterpretCast<float>(), 0.0f, count);
        } else {
            Cast(dstFp32, raw, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadToFp32G(const GlobalTensor<GT> &src, uint64_t offset, uint32_t count,
                                       LocalTensor<float> &dstFp32)
    {
        LocalTensor<GT> raw = gInBuf_.Get<GT>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(GT)), 0, 0, 0};
        DataCopyPadExtParams<GT> padParams{false, 0, 0, 0};
        DataCopyPad(raw, src[offset], copyParams, padParams);
        PipeBarrier<PIPE_ALL>();
        if constexpr (std::is_same<GT, float>::value) {
            Adds(dstFp32, raw.template ReinterpretCast<float>(), 0.0f, count);
        } else {
            Cast(dstFp32, raw, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreFromFp32Y(LocalTensor<float> &srcFp32, uint64_t offset, uint32_t count)
    {
        LocalTensor<XT> out = yOutBuf_.Get<XT>();
        if constexpr (std::is_same<XT, float>::value) {
            Adds(out.template ReinterpretCast<float>(), srcFp32, 0.0f, count);
        } else {
            Cast(out, srcFp32, RoundMode::CAST_RINT, count);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(XT)), 0, 0, 0};
        DataCopyPad(yGm_[offset], out, copyParams);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> xFp32 = xFp32Buf_.Get<float>();
        LocalTensor<float> gFp32 = gFp32Buf_.Get<float>();
        LocalTensor<float> tmp = tmpBuf_.Get<float>();

        for (uint32_t row = startRow_; row < endRow_; ++row) {
            uint64_t rowBase = static_cast<uint64_t>(row) * rowLen_;

            // Pass 1: accumulate sum(x^2) in FP32
            float sumSq = 0.0f;
            for (uint32_t col = 0; col < rowLen_; col += tileLen_) {
                uint32_t cur = (col + tileLen_ <= rowLen_) ? tileLen_ : (rowLen_ - col);
                LoadToFp32X(xGm_, rowBase + col, cur, xFp32);
                Mul(tmp, xFp32, xFp32, cur);
                PipeBarrier<PIPE_V>();
                ReduceSum(tmp, tmp, gFp32, cur);
                PipeBarrier<PIPE_ALL>();
                sumSq += tmp.GetValue(0);
            }

            float meanSq = sumSq * invRowLen_;
            float invRms = 1.0f / sqrt(meanSq + epsilon_);
            rstdGm_.SetValue(row, invRms);

            // Pass 2: normalize and scale by gamma
            for (uint32_t col = 0; col < rowLen_; col += tileLen_) {
                uint32_t cur = (col + tileLen_ <= rowLen_) ? tileLen_ : (rowLen_ - col);
                if (rowLen_ > tileLen_) {
                    LoadToFp32X(xGm_, rowBase + col, cur, xFp32);
                }
                LoadToFp32G(gammaGm_, col, cur, gFp32);
                Muls(tmp, xFp32, invRms, cur);
                PipeBarrier<PIPE_V>();
                Mul(tmp, tmp, gFp32, cur);
                PipeBarrier<PIPE_V>();
                StoreFromFp32Y(tmp, rowBase + col, cur);
            }
        }
    }

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> xInBuf_, gInBuf_, xFp32Buf_, gFp32Buf_, tmpBuf_, yOutBuf_;
    GlobalTensor<XT> xGm_, yGm_;
    GlobalTensor<GT> gammaGm_;
    GlobalTensor<float> rstdGm_;
    uint32_t numRows_{0}, rowLen_{0}, tileLen_{0}, usedCores_{1};
    uint32_t startRow_{0}, endRow_{0};
    float epsilon_{1e-6f};
    float invRowLen_{1.0f};
};

template <typename XT, typename GT>
__aicore__ inline void LaunchRmsNorm(GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd,
                                     const RmsNormTilingData &t)
{
    RmsNormKernel<XT, GT> op;
    op.Init(x, gamma, y, rstd, t.numRows, t.rowLen, t.epsilon, t.invRowLen, t.tileLen, t.usedCores);
    op.Process();
}

extern "C" __global__ __aicore__ void rms_norm(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR y, GM_ADDR rstd, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    if (GetBlockIdx() >= tilingData.usedCores) {
        return;
    }
    if (tilingData.xDtype == 0) {
        if (tilingData.gammaDtype == 0) {
            LaunchRmsNorm<half, half>(x, gamma, y, rstd, tilingData);
        } else {
            LaunchRmsNorm<half, float>(x, gamma, y, rstd, tilingData);
        }
    } else if (tilingData.xDtype == 1) {
        if (tilingData.gammaDtype == 1) {
            LaunchRmsNorm<bfloat16_t, bfloat16_t>(x, gamma, y, rstd, tilingData);
        } else {
            LaunchRmsNorm<bfloat16_t, float>(x, gamma, y, rstd, tilingData);
        }
    } else {
        LaunchRmsNorm<float, float>(x, gamma, y, rstd, tilingData);
    }
}

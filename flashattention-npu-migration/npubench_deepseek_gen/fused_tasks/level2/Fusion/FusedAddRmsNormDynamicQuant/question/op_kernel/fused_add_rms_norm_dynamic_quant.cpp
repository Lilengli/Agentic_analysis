#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void fused_add_rms_norm_dynamic_quant(
    GM_ADDR x, GM_ADDR residual, GM_ADDR gamma,
    GM_ADDR y_q, GM_ADDR scale, GM_ADDR r_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(t, tiling);

    uint32_t coreIdx = GetBlockIdx();
    if (coreIdx >= t.usedCores) {
        return;
    }

    uint32_t rowsPerCore = t.numRows / t.usedCores;
    uint32_t rem = t.numRows % t.usedCores;
    uint32_t startRow = coreIdx * rowsPerCore + (coreIdx < rem ? coreIdx : rem);
    uint32_t endRow = startRow + rowsPerCore + (coreIdx < rem ? 1U : 0U);
    if (startRow >= endRow) {
        return;
    }

    uint32_t rowLen = t.rowLen;
    uint64_t totalElems = static_cast<uint64_t>(t.numRows) * rowLen;

    GlobalTensor<half> xGm, resGm, gammaGm, rOutGm;
    GlobalTensor<int8_t> yQGm;
    GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer((__gm__ half *)x, totalElems);
    resGm.SetGlobalBuffer((__gm__ half *)residual, totalElems);
    gammaGm.SetGlobalBuffer((__gm__ half *)gamma, rowLen);
    yQGm.SetGlobalBuffer((__gm__ int8_t *)y_q, totalElems);
    scaleGm.SetGlobalBuffer((__gm__ float *)scale, t.numRows);
    rOutGm.SetGlobalBuffer((__gm__ half *)r_out, totalElems);

    // Total UB for rowLen=7168:
    //   xIn(14KB) + resIn(14KB) + gFp32(28KB) + rFp32(28KB) + yFp32(28KB) + tmpFp32(28KB)
    //   + yHalf(14KB) + yInt8(7KB) + work(2KB) = 163 KB < 192 KB (100% single-pass UB-resident!)
    TPipe pipe;
    uint32_t alignRowLen = ((rowLen + 31U) / 32U) * 32U;
    TBuf<TPosition::VECCALC> xInBuf, resInBuf, gFp32Buf, rFp32Buf, yFp32Buf, tmpFp32Buf, yHalfBuf, yInt8Buf, workBuf;
    pipe.InitBuffer(xInBuf, alignRowLen * sizeof(half));
    pipe.InitBuffer(resInBuf, alignRowLen * sizeof(half));
    pipe.InitBuffer(gFp32Buf, alignRowLen * sizeof(float));
    pipe.InitBuffer(rFp32Buf, alignRowLen * sizeof(float));
    pipe.InitBuffer(yFp32Buf, alignRowLen * sizeof(float));
    pipe.InitBuffer(tmpFp32Buf, alignRowLen * sizeof(float));
    pipe.InitBuffer(yHalfBuf, alignRowLen * sizeof(half));
    pipe.InitBuffer(yInt8Buf, alignRowLen * sizeof(int8_t));
    pipe.InitBuffer(workBuf, 2048);

    LocalTensor<half> xIn = xInBuf.Get<half>();
    LocalTensor<half> resIn = resInBuf.Get<half>();
    LocalTensor<float> gFp32 = gFp32Buf.Get<float>();
    LocalTensor<float> rFp32 = rFp32Buf.Get<float>();
    LocalTensor<float> yFp32 = yFp32Buf.Get<float>();
    LocalTensor<float> tmpFp32 = tmpFp32Buf.Get<float>();
    LocalTensor<half> yHalf = yHalfBuf.Get<half>();
    LocalTensor<int8_t> yInt8 = yInt8Buf.Get<int8_t>();
    LocalTensor<float> work = workBuf.Get<float>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));

    // Load gamma ONCE per core and keep in FP32 UB across all assigned rows
    DataCopy(yHalf, gammaGm, rowLen);
    SetFlag<HardEvent::MTE2_V>(evMte2V);
    WaitFlag<HardEvent::MTE2_V>(evMte2V);
    Cast(gFp32, yHalf, RoundMode::CAST_NONE, rowLen);
    PipeBarrier<PIPE_V>();

    for (uint32_t row = startRow; row < endRow; ++row) {
        uint64_t rowBase = static_cast<uint64_t>(row) * rowLen;

        // 1. Burst load x and residual in parallel
        DataCopy(xIn, xGm[rowBase], rowLen);
        DataCopy(resIn, resGm[rowBase], rowLen);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        // 2. r = x + residual in FP32; asynchronously store r_out (FP16) while computing RMSNorm!
        Cast(rFp32, xIn, RoundMode::CAST_NONE, rowLen);
        Cast(tmpFp32, resIn, RoundMode::CAST_NONE, rowLen);
        PipeBarrier<PIPE_V>();
        Add(rFp32, rFp32, tmpFp32, rowLen);
        PipeBarrier<PIPE_V>();

        Cast(yHalf, rFp32, RoundMode::CAST_RINT, rowLen);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(rOutGm[rowBase], yHalf, rowLen);
        SetFlag<HardEvent::MTE3_V>(evMte3V);

        // 3. RMSNorm: invRms = 1 / sqrt(mean(r^2) + eps), y = r * invRms * gamma
        Mul(tmpFp32, rFp32, rFp32, rowLen);
        PipeBarrier<PIPE_V>();
        ReduceSum(work, tmpFp32, yFp32, rowLen);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float sumSq = work.GetValue(0);
        float invRms = 1.0f / sqrt(sumSq * t.invRowLen + t.epsilon);

        Muls(yFp32, rFp32, invRms, rowLen);
        PipeBarrier<PIPE_V>();
        Mul(yFp32, yFp32, gFp32, rowLen);
        PipeBarrier<PIPE_V>();

        // 4. Per-token symmetric INT8 Dynamic Quantization: scale = max(|y|) / 127
        Abs(tmpFp32, yFp32, rowLen);
        PipeBarrier<PIPE_V>();
        ReduceMax(work, tmpFp32, rFp32, rowLen, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float absMax = work.GetValue(0);
        float sc = (absMax > 1e-12f) ? (absMax / 127.0f) : 1.0f;
        float invSc = (absMax > 1e-12f) ? (127.0f / absMax) : 0.0f;
        work.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams scCopyParams{1, sizeof(float), 0, 0, 0};
        DataCopyPad(scaleGm[row], work, scCopyParams);

        Muls(tmpFp32, yFp32, invSc, rowLen);
        PipeBarrier<PIPE_V>();
        // Wait for r_out MTE3 to finish reading yHalf before reusing yHalf for FP32->FP16->INT8 cast!
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        Cast(yHalf, tmpFp32, RoundMode::CAST_RINT, rowLen);
        PipeBarrier<PIPE_V>();
        Cast(yInt8, yHalf, RoundMode::CAST_RINT, rowLen);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(yQGm[rowBase], yInt8, rowLen);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
    }
}

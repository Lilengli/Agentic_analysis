#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void fused_swi_glu_dynamic_quant(
    GM_ADDR x, GM_ADDR y_q, GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling)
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

    uint32_t interDim = t.interDim;
    uint32_t fullDim = interDim * 2U;

    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> yQGm;
    GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer((__gm__ half *)x, static_cast<uint64_t>(t.numRows) * fullDim);
    yQGm.SetGlobalBuffer((__gm__ int8_t *)y_q, static_cast<uint64_t>(t.numRows) * interDim);
    scaleGm.SetGlobalBuffer((__gm__ float *)scale, t.numRows);

    // Total UB for interDim=2048:
    //   gateIn(4KB) + upIn(4KB) + gateFp32(8KB) + upFp32(8KB) + tmpFp32(8KB) + yFp32(8KB)
    //   + yHalf(4KB) + yInt8(2KB) + work(2KB) = 48 KB << 192 KB!
    TPipe pipe;
    uint32_t alignInter = ((interDim + 31U) / 32U) * 32U;
    TBuf<TPosition::VECCALC> gateInBuf, upInBuf, gateFp32Buf, upFp32Buf, tmpFp32Buf, yFp32Buf, yHalfBuf, yInt8Buf, workBuf;
    pipe.InitBuffer(gateInBuf, alignInter * sizeof(half));
    pipe.InitBuffer(upInBuf, alignInter * sizeof(half));
    pipe.InitBuffer(gateFp32Buf, alignInter * sizeof(float));
    pipe.InitBuffer(upFp32Buf, alignInter * sizeof(float));
    pipe.InitBuffer(tmpFp32Buf, alignInter * sizeof(float));
    pipe.InitBuffer(yFp32Buf, alignInter * sizeof(float));
    pipe.InitBuffer(yHalfBuf, alignInter * sizeof(half));
    pipe.InitBuffer(yInt8Buf, alignInter * sizeof(int8_t));
    pipe.InitBuffer(workBuf, 2048);

    LocalTensor<half> gateIn = gateInBuf.Get<half>();
    LocalTensor<half> upIn = upInBuf.Get<half>();
    LocalTensor<float> gateFp32 = gateFp32Buf.Get<float>();
    LocalTensor<float> upFp32 = upFp32Buf.Get<float>();
    LocalTensor<float> tmpFp32 = tmpFp32Buf.Get<float>();
    LocalTensor<float> yFp32 = yFp32Buf.Get<float>();
    LocalTensor<half> yHalf = yHalfBuf.Get<half>();
    LocalTensor<int8_t> yInt8 = yInt8Buf.Get<int8_t>();
    LocalTensor<float> work = workBuf.Get<float>();

    event_t evMte2V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_V));
    event_t evVMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE2));
    event_t evVMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_MTE3));
    event_t evMte3V = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_V));
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));

    for (uint32_t row = startRow; row < endRow; ++row) {
        uint64_t inBase = static_cast<uint64_t>(row) * fullDim;
        uint64_t outBase = static_cast<uint64_t>(row) * interDim;

        // 1. Burst load gate and up halves in parallel
        DataCopy(gateIn, xGm[inBase], interDim);
        DataCopy(upIn, xGm[inBase + interDim], interDim);
        SetFlag<HardEvent::MTE2_V>(evMte2V);
        WaitFlag<HardEvent::MTE2_V>(evMte2V);

        // 2. SwiGLU(gate, up) = (gate / (1 + exp(-gate))) * up in FP32
        Cast(gateFp32, gateIn, RoundMode::CAST_NONE, interDim);
        Cast(upFp32, upIn, RoundMode::CAST_NONE, interDim);
        PipeBarrier<PIPE_V>();

        Muls(tmpFp32, gateFp32, -1.0f, interDim);
        PipeBarrier<PIPE_V>();
        Exp(tmpFp32, tmpFp32, interDim);
        PipeBarrier<PIPE_V>();
        Adds(tmpFp32, tmpFp32, 1.0f, interDim);
        PipeBarrier<PIPE_V>();
        Div(yFp32, gateFp32, tmpFp32, interDim);
        PipeBarrier<PIPE_V>();
        Mul(yFp32, yFp32, upFp32, interDim);
        PipeBarrier<PIPE_V>();

        // 3. Per-token symmetric INT8 Dynamic Quantization
        Abs(tmpFp32, yFp32, interDim);
        PipeBarrier<PIPE_V>();
        ReduceMax(work, tmpFp32, gateFp32, interDim, false);
        SetFlag<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::V_S>(evVS);
        float absMax = work.GetValue(0);
        float sc = (absMax > 1e-12f) ? (absMax / 127.0f) : 1.0f;
        float invSc = (absMax > 1e-12f) ? (127.0f / absMax) : 0.0f;
        work.SetValue(0, sc);
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams scCopyParams{1, sizeof(float), 0, 0, 0};
        DataCopyPad(scaleGm[row], work, scCopyParams);

        Muls(tmpFp32, yFp32, invSc, interDim);
        PipeBarrier<PIPE_V>();
        Cast(yHalf, tmpFp32, RoundMode::CAST_RINT, interDim);
        PipeBarrier<PIPE_V>();
        Cast(yInt8, yHalf, RoundMode::CAST_RINT, interDim);
        SetFlag<HardEvent::V_MTE3>(evVMte3);
        WaitFlag<HardEvent::V_MTE3>(evVMte3);
        DataCopy(yQGm[outBase], yInt8, interDim);
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::V_MTE2>(evVMte2);
        WaitFlag<HardEvent::V_MTE2>(evVMte2);
    }
}

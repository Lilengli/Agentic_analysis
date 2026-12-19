#include "kernel_operator.h"

using namespace AscendC;

class KernelFusedTopkWeightedAdd {
public:
    __aicore__ inline KernelFusedTopkWeightedAdd() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weights, GM_ADDR residual, GM_ADDR y,
        uint32_t numRows, uint32_t topK, uint32_t rowLen,
        uint32_t tileCols, uint32_t numColTiles,
        uint32_t totalTasks, uint32_t usedCores)
    {
        this->numRows = numRows;
        this->topK = topK;
        this->rowLen = rowLen;
        this->tileCols = tileCols;
        this->numColTiles = numColTiles;
        this->totalTasks = totalTasks;
        this->usedCores = usedCores;
        this->blockIdx = GetBlockIdx();

        uint64_t xElems = static_cast<uint64_t>(numRows) * topK * rowLen;
        uint64_t wElems = static_cast<uint64_t>(numRows) * topK;
        uint64_t rElems = static_cast<uint64_t>(numRows) * rowLen;

        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), xElems);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weights), wElems);
        resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(residual), rElems);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), rElems);

        // Double-buffered input & output queues for peak MTE2/V/MTE3 overlap
        pipe.InitBuffer(inQueue, 2, tileCols * sizeof(half));
        pipe.InitBuffer(outQueue, 2, tileCols * sizeof(half));
        pipe.InitBuffer(accBuf, tileCols * sizeof(float));
        pipe.InitBuffer(tmpBuf, tileCols * sizeof(float));
        // Small 64-byte UB buffer for row weights (supports topK <= 32)
        pipe.InitBuffer(wBuf, 64);
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> accF32 = accBuf.Get<float>();
        LocalTensor<float> tmpF32 = tmpBuf.Get<float>();
        LocalTensor<half> wUb = wBuf.Get<half>();

        uint32_t prevRow = 0xFFFFFFFFU;
        float wCache[32];

        // Strided 2D task distribution across all AIV cores
        for (uint32_t taskId = blockIdx; taskId < totalTasks; taskId += usedCores) {
            uint32_t row = taskId / numColTiles;
            uint32_t colTile = taskId % numColTiles;
            uint32_t colOff = colTile * tileCols;
            uint32_t curCols = rowLen - colOff;
            if (curCols > tileCols) {
                curCols = tileCols;
            }
            uint32_t alignCols = ((curCols + 15U) / 16U) * 16U;

            // Load weights[row, 0..topK) once per row with explicit MTE2 -> PIPE_S sync
            if (row != prevRow) {
                DataCopyExtParams wCopyParams{
                    1,
                    static_cast<uint32_t>(topK * sizeof(half)),
                    0,
                    0,
                    0
                };
                DataCopyPadExtParams<half> wPadParams{false, 0, 0, static_cast<half>(0.0f)};
                DataCopyPad(wUb, wGm[static_cast<uint64_t>(row) * topK], wCopyParams, wPadParams);
                event_t evMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
                SetFlag<HardEvent::MTE2_S>(evMte2S);
                WaitFlag<HardEvent::MTE2_S>(evMte2S);
                for (uint32_t k = 0; k < topK; ++k) {
                    wCache[k] = static_cast<float>(wUb.GetValue(k));
                }
                event_t evSMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
                SetFlag<HardEvent::S_MTE2>(evSMte2);
                WaitFlag<HardEvent::S_MTE2>(evSMte2);
                prevRow = row;
            }

            // 1. Load residual[row, colOff : colOff + curCols] into FP32 accumulator
            {
                LocalTensor<half> rIn = inQueue.AllocTensor<half>();
                uint64_t resOff = static_cast<uint64_t>(row) * rowLen + colOff;
                if (curCols == alignCols) {
                    DataCopy(rIn, resGm[resOff], curCols);
                } else {
                    DataCopyExtParams cp{1, static_cast<uint32_t>(curCols * sizeof(half)), 0, 0, 0};
                    DataCopyPadExtParams<half> pp{false, 0, 0, static_cast<half>(0.0f)};
                    DataCopyPad(rIn, resGm[resOff], cp, pp);
                }
                inQueue.EnQue(rIn);
                LocalTensor<half> rReady = inQueue.DeQue<half>();
                Cast(accF32, rReady, RoundMode::CAST_NONE, alignCols);
                inQueue.FreeTensor(rReady);
            }

            // 2. Accumulate sum_{k=0..topK-1} w[row, k] * x[row, k, colOff : colOff + curCols]
            uint64_t rowXBase = static_cast<uint64_t>(row) * topK * rowLen + colOff;
            for (uint32_t k = 0; k < topK; ++k) {
                LocalTensor<half> xIn = inQueue.AllocTensor<half>();
                uint64_t xOff = rowXBase + static_cast<uint64_t>(k) * rowLen;
                if (curCols == alignCols) {
                    DataCopy(xIn, xGm[xOff], curCols);
                } else {
                    DataCopyExtParams cp{1, static_cast<uint32_t>(curCols * sizeof(half)), 0, 0, 0};
                    DataCopyPadExtParams<half> pp{false, 0, 0, static_cast<half>(0.0f)};
                    DataCopyPad(xIn, xGm[xOff], cp, pp);
                }
                inQueue.EnQue(xIn);

                LocalTensor<half> xReady = inQueue.DeQue<half>();
                Cast(tmpF32, xReady, RoundMode::CAST_NONE, alignCols);
                inQueue.FreeTensor(xReady);
                PipeBarrier<PIPE_V>();
                Muls(tmpF32, tmpF32, wCache[k], alignCols);
                PipeBarrier<PIPE_V>();
                Add(accF32, accF32, tmpF32, alignCols);
                PipeBarrier<PIPE_V>();
            }

            // 3. Cast FP32 -> FP16 and store y[row, colOff : colOff + curCols]
            {
                LocalTensor<half> yOut = outQueue.AllocTensor<half>();
                Cast(yOut, accF32, RoundMode::CAST_RINT, alignCols);
                outQueue.EnQue(yOut);
                LocalTensor<half> yReady = outQueue.DeQue<half>();
                uint64_t yOff = static_cast<uint64_t>(row) * rowLen + colOff;
                if (curCols == alignCols) {
                    DataCopy(yGm[yOff], yReady, curCols);
                } else {
                    DataCopyExtParams cp{1, static_cast<uint32_t>(curCols * sizeof(half)), 0, 0, 0};
                    DataCopyPad(yGm[yOff], yReady, cp);
                }
                outQueue.FreeTensor(yReady);
            }
        }
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> wBuf;

    GlobalTensor<half> xGm;
    GlobalTensor<half> wGm;
    GlobalTensor<half> resGm;
    GlobalTensor<half> yGm;

    uint32_t numRows;
    uint32_t topK;
    uint32_t rowLen;
    uint32_t tileCols;
    uint32_t numColTiles;
    uint32_t totalTasks;
    uint32_t usedCores;
    uint32_t blockIdx;
};

extern "C" __global__ __aicore__ void fused_topk_weighted_add(
    GM_ADDR x, GM_ADDR weights, GM_ADDR residual, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    KernelFusedTopkWeightedAdd op;
    op.Init(
        x, weights, residual, y,
        tilingData.numRows, tilingData.topK, tilingData.rowLen,
        tilingData.tileCols, tilingData.numColTiles,
        tilingData.totalTasks, tilingData.usedCores);
    op.Process();
}

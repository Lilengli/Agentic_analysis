#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedTopkWeightedAddTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numRows);
    TILING_DATA_FIELD_DEF(uint32_t, topK);
    TILING_DATA_FIELD_DEF(uint32_t, rowLen);
    TILING_DATA_FIELD_DEF(uint32_t, tileCols);
    TILING_DATA_FIELD_DEF(uint32_t, numColTiles);
    TILING_DATA_FIELD_DEF(uint32_t, totalTasks);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedTopkWeightedAdd, FusedTopkWeightedAddTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedTopkWeightedAddTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xs = xShape->GetStorageShape();
    if (xs.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    uint32_t numRows = static_cast<uint32_t>(xs.GetDim(0));
    uint32_t topK = static_cast<uint32_t>(xs.GetDim(1));
    uint32_t rowLen = static_cast<uint32_t>(xs.GetDim(2));

    // Adaptive 2D (row, col_tile) decomposition:
    // Use 512-col tiles (14 tiles for H=7168) so even T=1 wakes 14 AIV cores,
    // T=3 wakes 42 cores, and T>=4 saturates all 48 AIV cores with 1024B-aligned bursts.
    // For very large T (>= 64), use 1024-col tiles (7 tiles for H=7168) to cut per-task weight loads in half.
    uint32_t tileCols = (numRows >= 64U && (rowLen % 1024U == 0U)) ? 1024U : 512U;
    uint32_t numColTiles = (rowLen + tileCols - 1U) / tileCols;
    uint32_t totalTasks = numRows * numColTiles;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, totalTasks));

    tiling.set_numRows(numRows);
    tiling.set_topK(topK);
    tiling.set_rowLen(rowLen);
    tiling.set_tileCols(tileCols);
    tiling.set_numColTiles(numColTiles);
    tiling.set_totalTasks(totalTasks);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = 0;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class FusedTopkWeightedAdd : public OpDef {
public:
    explicit FusedTopkWeightedAdd(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedTopkWeightedAdd);
} // namespace ops

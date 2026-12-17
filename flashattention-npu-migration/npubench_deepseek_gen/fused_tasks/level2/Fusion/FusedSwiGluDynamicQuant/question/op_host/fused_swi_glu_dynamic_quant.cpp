#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedSwiGluDynamicQuantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numRows);
    TILING_DATA_FIELD_DEF(uint32_t, interDim);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedSwiGluDynamicQuant, FusedSwiGluDynamicQuantTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedSwiGluDynamicQuantTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xs = xShape->GetStorageShape();
    uint32_t fullDim = static_cast<uint32_t>(xs.GetDim(xs.GetDimNum() - 1));
    if ((fullDim & 1U) != 0U) {
        return ge::GRAPH_FAILED;
    }
    uint32_t interDim = fullDim / 2U;
    uint32_t numRows = 1U;
    for (size_t i = 0; i + 1 < xs.GetDimNum(); ++i) {
        numRows *= static_cast<uint32_t>(xs.GetDim(i));
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numRows));

    tiling.set_numRows(numRows);
    tiling.set_interDim(interDim);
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
class FusedSwiGluDynamicQuant : public OpDef {
public:
    explicit FusedSwiGluDynamicQuant(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedSwiGluDynamicQuant);
} // namespace ops

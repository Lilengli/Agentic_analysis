#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(FusedAddRmsNormDynamicQuantTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numRows);
    TILING_DATA_FIELD_DEF(uint32_t, rowLen);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF(float, epsilon);
    TILING_DATA_FIELD_DEF(float, invRowLen);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedAddRmsNormDynamicQuant, FusedAddRmsNormDynamicQuantTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FusedAddRmsNormDynamicQuantTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &xs = xShape->GetStorageShape();
    uint32_t rowLen = static_cast<uint32_t>(xs.GetDim(xs.GetDimNum() - 1));
    uint32_t numRows = 1U;
    for (size_t i = 0; i + 1 < xs.GetDimNum(); ++i) {
        numRows *= static_cast<uint32_t>(xs.GetDim(i));
    }

    float epsilon = 1e-6f;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float *epsPtr = attrs->GetFloat(0);
        if (epsPtr != nullptr) {
            epsilon = *epsPtr;
        }
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = std::min<uint32_t>(aivNum, std::max<uint32_t>(1U, numRows));

    tiling.set_numRows(numRows);
    tiling.set_rowLen(rowLen);
    tiling.set_usedCores(usedCores);
    tiling.set_epsilon(epsilon);
    tiling.set_invRowLen(1.0f / static_cast<float>(rowLen));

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
class FusedAddRmsNormDynamicQuant : public OpDef {
public:
    explicit FusedAddRmsNormDynamicQuant(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("residual")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .AutoContiguous();
        this->Attr("epsilon")
            .AttrType(OPTIONAL)
            .Float(1e-6f);
        this->Output("y_q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND});
        this->Output("scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND});
        this->Output("r_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(FusedAddRmsNormDynamicQuant);
} // namespace ops

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(RmsNormTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, numRows);
    TILING_DATA_FIELD_DEF(uint32_t, rowLen);
    TILING_DATA_FIELD_DEF(uint32_t, xDtype);      // 0: fp16, 1: bf16, 2: fp32
    TILING_DATA_FIELD_DEF(uint32_t, gammaDtype);  // 0: fp16, 1: bf16, 2: fp32
    TILING_DATA_FIELD_DEF(float, epsilon);
    TILING_DATA_FIELD_DEF(float, invRowLen);
    TILING_DATA_FIELD_DEF(uint32_t, tileLen);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(RmsNorm, RmsNormTilingData)

static uint32_t MapDtype(ge::DataType dt)
{
    if (dt == ge::DT_FLOAT16) {
        return 0;
    }
    if (dt == ge::DT_BF16) {
        return 1;
    }
    return 2;
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    RmsNormTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    const auto *gammaShape = context->GetInputShape(1);
    if (xShape == nullptr || gammaShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &xStorage = xShape->GetStorageShape();
    const auto &gStorage = gammaShape->GetStorageShape();
    uint64_t rowLen64 = 1;
    for (size_t i = 0; i < gStorage.GetDimNum(); ++i) {
        rowLen64 *= static_cast<uint64_t>(gStorage.GetDim(i));
    }
    uint64_t totalElems = static_cast<uint64_t>(xStorage.GetShapeSize());
    uint64_t numRows64 = (rowLen64 > 0) ? (totalElems / rowLen64) : 0;

    float eps = 1e-6f;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float *epsPtr = attrs->GetAttrPointer<float>(0);
        if (epsPtr != nullptr) {
            eps = *epsPtr;
        }
    }

    uint32_t xDt = MapDtype(context->GetInputDesc(0)->GetDataType());
    uint32_t gDt = MapDtype(context->GetInputDesc(1)->GetDataType());

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(aivNum, std::max<uint64_t>(1, numRows64)));

    // 2048 floats = 8 KB per UB buffer; 6 buffers ~ 48 KB << 192 KB UB.
    constexpr uint32_t kTileLen = 2048;

    tiling.set_numRows(static_cast<uint32_t>(numRows64));
    tiling.set_rowLen(static_cast<uint32_t>(rowLen64));
    tiling.set_xDtype(xDt);
    tiling.set_gammaDtype(gDt);
    tiling.set_epsilon(eps);
    tiling.set_invRowLen(rowLen64 > 0 ? (1.0f / static_cast<float>(rowLen64)) : 0.0f);
    tiling.set_tileLen(kTileLen);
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
class RmsNorm : public OpDef {
public:
    explicit RmsNorm(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gamma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("rstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("epsilon").AttrType(OPTIONAL).Float(1e-6);

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(RmsNorm);
} // namespace ops

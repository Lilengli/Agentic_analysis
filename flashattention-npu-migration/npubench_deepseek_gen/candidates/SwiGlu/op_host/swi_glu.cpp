#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(SwiGluTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, outer);
    TILING_DATA_FIELD_DEF(uint64_t, blockLen);
    TILING_DATA_FIELD_DEF(uint32_t, tilesPerOuter);
    TILING_DATA_FIELD_DEF(uint32_t, tileLen);
    TILING_DATA_FIELD_DEF(uint32_t, dtypeCode);  // 0: fp16, 1: bf16, 2: fp32
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SwiGlu, SwiGluTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    SwiGluTilingData tiling;
    const auto *xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto &storage = xShape->GetStorageShape();
    int64_t rank = static_cast<int64_t>(storage.GetDimNum());
    if (rank <= 0) {
        return ge::GRAPH_FAILED;
    }

    int64_t dim = -1;
    const auto *attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *dimPtr = attrs->GetAttrPointer<int64_t>(0);
        if (dimPtr != nullptr) {
            dim = *dimPtr;
        }
    }
    if (dim < 0) {
        dim += rank;
    }
    if (dim < 0 || dim >= rank) {
        return ge::GRAPH_FAILED;
    }

    uint64_t outer = 1;
    for (int64_t i = 0; i < dim; ++i) {
        outer *= static_cast<uint64_t>(storage.GetDim(i));
    }
    uint64_t halfDim = static_cast<uint64_t>(storage.GetDim(dim)) / 2;
    uint64_t inner = 1;
    for (int64_t i = dim + 1; i < rank; ++i) {
        inner *= static_cast<uint64_t>(storage.GetDim(i));
    }
    uint64_t blockLen = halfDim * inner;

    constexpr uint32_t kTileLen = 2048;
    uint32_t tilesPerOuter = static_cast<uint32_t>((blockLen + kTileLen - 1) / kTileLen);
    uint64_t totalTiles = outer * tilesPerOuter;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(aivNum, std::max<uint64_t>(1, totalTiles)));

    ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeCode = (dt == ge::DT_FLOAT16) ? 0 : ((dt == ge::DT_BF16) ? 1 : 2);

    tiling.set_outer(outer);
    tiling.set_blockLen(blockLen);
    tiling.set_tilesPerOuter(tilesPerOuter);
    tiling.set_tileLen(kTileLen);
    tiling.set_dtypeCode(dtypeCode);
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
class SwiGlu : public OpDef {
public:
    explicit SwiGlu(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("dim")
            .AttrType(OPTIONAL)
            .Int(-1);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
        this->AICore().SetTiling(optiling::TilingFunc);
    }
};
OP_ADD(SwiGlu);
} // namespace ops

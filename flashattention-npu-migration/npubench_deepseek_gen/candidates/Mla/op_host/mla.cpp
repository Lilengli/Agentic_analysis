#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace optiling {

constexpr uint32_t kMaxBatch = 64;

BEGIN_TILING_DATA_DEF(MlaTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, batch);
    TILING_DATA_FIELD_DEF(uint32_t, totalQ);
    TILING_DATA_FIELD_DEF(uint32_t, numHeads);
    TILING_DATA_FIELD_DEF(uint32_t, kvHeads);
    TILING_DATA_FIELD_DEF(uint32_t, headSize);
    TILING_DATA_FIELD_DEF(uint32_t, headSizeRope);
    TILING_DATA_FIELD_DEF(uint32_t, numBlocks);
    TILING_DATA_FIELD_DEF(uint32_t, blockSize);
    TILING_DATA_FIELD_DEF(uint32_t, maxBlocksPerSeq);
    TILING_DATA_FIELD_DEF(uint32_t, dtypeCode);  // 0: fp16, 1: bf16
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF(float, scale);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, qSeqLens);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, kSeqLens);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, cuQSeqLens);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Mla, MlaTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    MlaTilingData tiling;
    const auto *qNopeShape = context->GetInputShape(0);
    const auto *qRopeShape = context->GetInputShape(1);
    const auto *kvNopeShape = context->GetInputShape(2);
    const auto *btShape = context->GetInputShape(4);
    if (qNopeShape == nullptr || qRopeShape == nullptr || kvNopeShape == nullptr || btShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &qn = qNopeShape->GetStorageShape();
    const auto &qr = qRopeShape->GetStorageShape();
    const auto &kn = kvNopeShape->GetStorageShape();
    const auto &bt = btShape->GetStorageShape();

    uint32_t totalQ = static_cast<uint32_t>(qn.GetDim(0));
    uint32_t numHeads = static_cast<uint32_t>(qn.GetDim(1));
    uint32_t headSize = static_cast<uint32_t>(qn.GetDim(2));
    uint32_t headSizeRope = static_cast<uint32_t>(qr.GetDim(2));
    uint32_t numBlocks = static_cast<uint32_t>(kn.GetDim(0));
    uint32_t blockSize = static_cast<uint32_t>(kn.GetDim(1));
    uint32_t kvHeads = static_cast<uint32_t>(kn.GetDim(2));
    uint32_t batch = static_cast<uint32_t>(bt.GetDim(0));
    uint32_t maxBlocksPerSeq = static_cast<uint32_t>(bt.GetDim(1));

    if (batch > kMaxBatch) {
        return ge::GRAPH_FAILED;
    }

    uint32_t qLens[kMaxBatch] = {0};
    uint32_t kLens[kMaxBatch] = {0};
    uint32_t cuQLens[kMaxBatch] = {0};

    const auto *attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto *qList = attrs->GetListInt(0);
    const auto *kList = attrs->GetListInt(1);
    if (qList == nullptr || kList == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t *qData = reinterpret_cast<const int64_t *>(qList->GetData());
    const int64_t *kData = reinterpret_cast<const int64_t *>(kList->GetData());

    uint32_t cu = 0;
    for (uint32_t i = 0; i < batch; ++i) {
        qLens[i] = static_cast<uint32_t>(qData[i]);
        kLens[i] = static_cast<uint32_t>(kData[i]);
        cuQLens[i] = cu;
        cu += qLens[i];
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t totalTasks = static_cast<uint64_t>(totalQ) * numHeads;
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(aivNum, std::max<uint64_t>(1, totalTasks)));

    ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeCode = (dt == ge::DT_BF16) ? 1 : 0;
    float scale = 1.0f / std::sqrt(static_cast<float>(headSize + headSizeRope));

    tiling.set_batch(batch);
    tiling.set_totalQ(totalQ);
    tiling.set_numHeads(numHeads);
    tiling.set_kvHeads(kvHeads);
    tiling.set_headSize(headSize);
    tiling.set_headSizeRope(headSizeRope);
    tiling.set_numBlocks(numBlocks);
    tiling.set_blockSize(blockSize);
    tiling.set_maxBlocksPerSeq(maxBlocksPerSeq);
    tiling.set_dtypeCode(dtypeCode);
    tiling.set_usedCores(usedCores);
    tiling.set_scale(scale);
    tiling.set_qSeqLens(qLens);
    tiling.set_kSeqLens(kLens);
    tiling.set_cuQSeqLens(cuQLens);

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
class Mla : public OpDef {
public:
    explicit Mla(const char *name) : OpDef(name)
    {
        this->Input("query_nope")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("query_rope")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("kv_nope_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("kv_rope_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("block_tables")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Attr("q_seqlen_list")
            .AttrType(REQUIRED)
            .ListInt();
        this->Attr("k_seqlen_list")
            .AttrType(REQUIRED)
            .ListInt();
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(Mla);
} // namespace ops

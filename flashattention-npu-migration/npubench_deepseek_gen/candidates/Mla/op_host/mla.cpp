#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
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
    TILING_DATA_FIELD_DEF(uint32_t, headChunk);
    TILING_DATA_FIELD_DEF(uint32_t, headChunks);
    TILING_DATA_FIELD_DEF(uint32_t, dtypeCode);  // 0: fp16, 1: bf16
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);  // number of AIC groups (2 AIV workers per AIC)
    TILING_DATA_FIELD_DEF(uint32_t, workerWsBytes);
    TILING_DATA_FIELD_DEF(float, scale);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, qSeqLens);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, kSeqLens);
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 64, cuQSeqLens);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, qkNopeTiling);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, qkRopeTiling);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, pvTiling);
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

    if (batch > kMaxBatch || kvHeads != 1) {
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

    // Tile across heads in chunks of 64 so:
    //  - 4x higher Cube arithmetic intensity on K_nope/K_rope/V (4x less KV traffic vs headChunk=16!)
    //  - 16 requests x 2 head chunks = 32 tasks across ALL 24 AICs (max 2 tasks/AIC = 32 KV blocks vs 96!)
    //  - Per-worker O_acc [64, 512] FP32 = 128 KB UB-resident + 40 KB shared scratch = 172 KB < 192 KB
    //  - Per-worker L2 relay workspace = 208 KB (48 workers = 10.0 MB << 192 MB L2)
    uint32_t headChunk = std::min<uint32_t>(64, numHeads);
    uint32_t headChunks = (numHeads + headChunk - 1) / headChunk;
    uint64_t totalTasks = static_cast<uint64_t>(totalQ) * headChunks;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(aicNum, std::max<uint64_t>(1, totalTasks)));

    ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeCode = (dt == ge::DT_BF16) ? 1 : 0;
    auto mmDt = (dtypeCode == 1) ? matmul_tiling::DataType::DT_BF16 : matmul_tiling::DataType::DT_FLOAT16;
    float scale = 1.0f / std::sqrt(static_cast<float>(headSize + headSizeRope));

    // MM1: Q_nope [headChunk, headSize] x K_nope^T [headSize, blockSize] -> FP32 [headChunk, blockSize]
    matmul_tiling::MatmulApiTiling qkNopeTiling(ascendcPlatform);
    qkNopeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    qkNopeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
    qkNopeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    qkNopeTiling.SetOrgShape(headChunk, blockSize, headSize);
    qkNopeTiling.SetShape(headChunk, blockSize, headSize);
    qkNopeTiling.SetBias(false);
    qkNopeTiling.SetBufferSpace(-1, -1, -1);
    if (qkNopeTiling.GetTiling(tiling.qkNopeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    // MM2: Q_rope [headChunk, headSizeRope] x K_rope^T [headSizeRope, blockSize] -> FP32 [headChunk, blockSize]
    matmul_tiling::MatmulApiTiling qkRopeTiling(ascendcPlatform);
    qkRopeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    qkRopeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
    qkRopeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    qkRopeTiling.SetOrgShape(headChunk, blockSize, headSizeRope);
    qkRopeTiling.SetShape(headChunk, blockSize, headSizeRope);
    qkRopeTiling.SetBias(false);
    qkRopeTiling.SetBufferSpace(-1, -1, -1);
    if (qkRopeTiling.GetTiling(tiling.qkRopeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    // MM3: P [headChunk, blockSize] x V (=K_nope) [blockSize, headSize] -> FP32 [headChunk, headSize]
    matmul_tiling::MatmulApiTiling pvTiling(ascendcPlatform);
    pvTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    pvTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    pvTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    pvTiling.SetOrgShape(headChunk, headSize, blockSize);
    pvTiling.SetShape(headChunk, headSize, blockSize);
    pvTiling.SetBias(false);
    pvTiling.SetBufferSpace(-1, -1, -1);
    if (pvTiling.GetTiling(tiling.pvTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    auto align512 = [](uint32_t x) { return ((x + 511U) / 512U) * 512U; };
    uint32_t sBytes = align512(headChunk * blockSize * sizeof(float));
    uint32_t pBytes = align512(headChunk * blockSize * 2U);
    uint32_t oBytes = align512(headChunk * headSize * sizeof(float));
    uint32_t workerWsBytes = sBytes * 2U + pBytes + oBytes;

    tiling.set_batch(batch);
    tiling.set_totalQ(totalQ);
    tiling.set_numHeads(numHeads);
    tiling.set_kvHeads(kvHeads);
    tiling.set_headSize(headSize);
    tiling.set_headSizeRope(headSizeRope);
    tiling.set_numBlocks(numBlocks);
    tiling.set_blockSize(blockSize);
    tiling.set_maxBlocksPerSeq(maxBlocksPerSeq);
    tiling.set_headChunk(headChunk);
    tiling.set_headChunks(headChunks);
    tiling.set_dtypeCode(dtypeCode);
    tiling.set_usedCores(usedCores);
    tiling.set_workerWsBytes(workerWsBytes);
    tiling.set_scale(scale);
    tiling.set_qSeqLens(qLens);
    tiling.set_kSeqLens(kLens);
    tiling.set_cuQSeqLens(cuQLens);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t userWorkspaceSize = static_cast<size_t>(usedCores) * 2U * workerWsBytes;
        ws[0] = sysWorkspaceSize + userWorkspaceSize + 16 * 1024 * 1024;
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
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("query_rope")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("kv_nope_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("kv_rope_cache")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("block_tables")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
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

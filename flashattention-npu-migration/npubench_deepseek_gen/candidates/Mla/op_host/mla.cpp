#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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
    TILING_DATA_FIELD_DEF(uint32_t, numSplits);  // Split-KV factor (1 = no split, 2/3 = parallel KV split + L2 merge)
    TILING_DATA_FIELD_DEF(uint32_t, maxTileS);   // 256 when pairing physically adjacent 128-token KV blocks, else blockSize
    TILING_DATA_FIELD_DEF(uint32_t, workerWsBytes);
    TILING_DATA_FIELD_DEF(uint64_t, splitWsOffset);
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
    uint32_t minKLen = UINT32_MAX;
    for (uint32_t i = 0; i < batch; ++i) {
        qLens[i] = static_cast<uint32_t>(qData[i]);
        kLens[i] = static_cast<uint32_t>(kData[i]);
        cuQLens[i] = cu;
        cu += qLens[i];
        if (kLens[i] < minKLen) {
            minKLen = kLens[i];
        }
    }

    // Tile across heads in chunks of 128 so:
    //  - Maximum Cube arithmetic intensity: K_nope, K_rope, V are read ONCE for all 128 heads!
    //  - On B=16, numHeads=128, KV=2048 -> baseTasks=16, Split-KV=3 -> 48 tasks = exact 1 task/AIV, 2/AIC
    //    (only 10.7 KV blocks/AIC vs 21.3 in Round-7 = 2x fewer Cube launches & 2x less KV reads!)
    //  - oAcc lives in L2 (directly aliased to splitOGm when numSplits > 1 -> zero copy on flush!)
    //  - Total UB = 132.5 KB < 192 KB with 64 KB 32-row burst transfers.
    uint32_t headChunk = std::min<uint32_t>(128, numHeads);
    uint32_t headChunks = (numHeads + headChunk - 1) / headChunk;
    uint64_t baseTasks = static_cast<uint64_t>(totalQ) * headChunks;

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    uint32_t minKvBlocks = (minKLen != UINT32_MAX && blockSize > 0) ? (minKLen / blockSize) : 0U;
    uint32_t numSplits = 1U;
    if (minKvBlocks >= 8U && baseTasks > 0 && baseTasks < static_cast<uint64_t>(aicNum) * 2U) {
        if (minKvBlocks >= 12U && ((baseTasks * 3ULL) % aicNum == 0ULL)) {
            numSplits = 3U;
        } else if (minKvBlocks >= 8U && ((baseTasks * 2ULL) % aicNum == 0ULL)) {
            numSplits = 2U;
        } else if (minKvBlocks >= 12U && (baseTasks % aicNum != 0ULL)) {
            numSplits = 3U;
        } else if (minKvBlocks >= 8U && (baseTasks % aicNum != 0ULL)) {
            numSplits = 2U;
        }
    }
    uint64_t totalTasks = baseTasks * numSplits;
    uint32_t usedCores = static_cast<uint32_t>(std::min<uint64_t>(aicNum, std::max<uint64_t>(1, totalTasks)));
    // Pair up to 6 physically adjacent 128-token KV blocks into a single 768-token Cube tile!
    // On B=16, KV=2048, Split-KV=3 -> split lengths are 5/5/6 blocks (640/640/768 tokens), so EVERY
    // worker completes its entire split in 1 SINGLE Cube iteration with ZERO Step-5 oAccGm L2 R+W!
    uint32_t maxTileS = blockSize;
    if (blockSize == 128U && minKvBlocks >= 6U) {
        maxTileS = 768U;
    } else if (blockSize == 128U && minKvBlocks >= 4U) {
        maxTileS = 512U;
    } else if (blockSize == 128U && minKvBlocks >= 2U) {
        maxTileS = 256U;
    }

    ge::DataType dt = context->GetInputDesc(0)->GetDataType();
    uint32_t dtypeCode = (dt == ge::DT_BF16) ? 1 : 0;

    // Safe serialized raw-POD-bytes host tiling cache (never copies TCubeTiling/TilingDef structs!):
    // Eliminates 3x MatmulApiTiling::GetTiling() CPU calls (~25 us) on repeated shapes.
    struct MlaRawCacheEntry {
        uint32_t batch = 0, totalQ = 0, numHeads = 0, headSize = 0, headSizeRope = 0;
        uint32_t numBlocks = 0, blockSize = 0, maxBlocksPerSeq = 0, dtypeCode = 0;
        uint32_t usedCores = 0;
        uint32_t qLens[kMaxBatch]{};
        uint32_t kLens[kMaxBatch]{};
        size_t dataSize = 0;
        size_t wsSize = 0;
        uint8_t rawBytes[4096];
        bool valid = false;
    };
    static thread_local MlaRawCacheEntry cache[8];
    static thread_local uint32_t nextSlot = 0U;

    for (uint32_t i = 0; i < 8U; ++i) {
        if (cache[i].valid && cache[i].batch == batch && cache[i].totalQ == totalQ &&
            cache[i].numHeads == numHeads && cache[i].headSize == headSize &&
            cache[i].headSizeRope == headSizeRope && cache[i].numBlocks == numBlocks &&
            cache[i].blockSize == blockSize && cache[i].maxBlocksPerSeq == maxBlocksPerSeq &&
            cache[i].dtypeCode == dtypeCode &&
            cache[i].dataSize <= context->GetRawTilingData()->GetCapacity() &&
            std::memcmp(cache[i].qLens, qLens, batch * sizeof(uint32_t)) == 0 &&
            std::memcmp(cache[i].kLens, kLens, batch * sizeof(uint32_t)) == 0) {
            std::memcpy(context->GetRawTilingData()->GetData(), cache[i].rawBytes, cache[i].dataSize);
            context->GetRawTilingData()->SetDataSize(cache[i].dataSize);
            context->SetBlockDim(cache[i].usedCores);
            size_t *ws = context->GetWorkspaceSizes(1);
            if (ws != nullptr) {
                ws[0] = cache[i].wsSize;
            }
            return ge::GRAPH_SUCCESS;
        }
    }

    auto mmDt = (dtypeCode == 1) ? matmul_tiling::DataType::DT_BF16 : matmul_tiling::DataType::DT_FLOAT16;
    float scale = 1.0f / std::sqrt(static_cast<float>(headSize + headSizeRope));

    // MM1: Q_nope [headChunk, headSize] x K_nope^T [headSize, maxTileS] -> FP32 [headChunk, maxTileS]
    matmul_tiling::MatmulApiTiling qkNopeTiling(ascendcPlatform);
    qkNopeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    qkNopeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
    qkNopeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    qkNopeTiling.SetOrgShape(headChunk, maxTileS, headSize);
    qkNopeTiling.SetShape(headChunk, maxTileS, headSize);
    qkNopeTiling.SetBias(false);
    qkNopeTiling.SetBufferSpace(-1, -1, -1);
    if (qkNopeTiling.GetTiling(tiling.qkNopeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    // MM2: Q_rope [headChunk, headSizeRope] x K_rope^T [headSizeRope, maxTileS] -> FP32 [headChunk, maxTileS]
    matmul_tiling::MatmulApiTiling qkRopeTiling(ascendcPlatform);
    qkRopeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    qkRopeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, true);
    qkRopeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    qkRopeTiling.SetOrgShape(headChunk, maxTileS, headSizeRope);
    qkRopeTiling.SetShape(headChunk, maxTileS, headSizeRope);
    qkRopeTiling.SetBias(false);
    qkRopeTiling.SetBufferSpace(-1, -1, -1);
    if (qkRopeTiling.GetTiling(tiling.qkRopeTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    // MM3: P [headChunk, maxTileS] x V (=K_nope) [maxTileS, headSize] -> FP32 [headChunk, headSize]
    matmul_tiling::MatmulApiTiling pvTiling(ascendcPlatform);
    pvTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    pvTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, mmDt, false);
    pvTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    pvTiling.SetOrgShape(headChunk, headSize, maxTileS);
    pvTiling.SetShape(headChunk, headSize, maxTileS);
    pvTiling.SetBias(false);
    pvTiling.SetBufferSpace(-1, -1, -1);
    if (pvTiling.GetTiling(tiling.pvTiling) == -1) {
        return ge::GRAPH_FAILED;
    }

    auto align512 = [](uint64_t x) { return ((x + 511ULL) / 512ULL) * 512ULL; };
    uint32_t sBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(headChunk) * maxTileS * sizeof(float)));
    uint32_t pBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(headChunk) * maxTileS * 2U));
    uint32_t oBytes = static_cast<uint32_t>(align512(static_cast<uint64_t>(headChunk) * headSize * sizeof(float)));
    // mmQkRope accumulates directly onto sNopeWs via FixPipe FP32 AtomicAdd (enAtomic=1),
    // eliminating sRopeWs completely!
    uint32_t workerWsBytes = sBytes + pBytes + oBytes * ((numSplits == 1U) ? 2U : 1U);

    uint64_t splitWsOffset = align512(static_cast<uint64_t>(usedCores) * 2ULL * workerWsBytes);
    uint64_t splitWsBytes = 0ULL;
    if (numSplits > 1U) {
        uint64_t splitOBytes = align512(totalTasks * headChunk * headSize * sizeof(float));
        uint64_t splitMLBytes = align512(totalTasks * 128ULL * sizeof(float));
        splitWsBytes = splitOBytes + splitMLBytes * 2ULL;
    }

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
    tiling.set_numSplits(numSplits);
    tiling.set_maxTileS(maxTileS);
    tiling.set_workerWsBytes(workerWsBytes);
    tiling.set_splitWsOffset(splitWsOffset);
    tiling.set_scale(scale);
    tiling.set_qSeqLens(qLens);
    tiling.set_kSeqLens(kLens);
    tiling.set_cuQSeqLens(cuQLens);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    size_t dataSize = tiling.GetDataSize();
    context->GetRawTilingData()->SetDataSize(dataSize);

    size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t userWorkspaceSize = static_cast<size_t>(splitWsOffset + splitWsBytes);
    size_t totalWsSize = sysWorkspaceSize + userWorkspaceSize + 16 * 1024 * 1024;
    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        ws[0] = totalWsSize;
    }

    if (dataSize <= sizeof(cache[0].rawBytes)) {
        auto &e = cache[nextSlot];
        e.batch = batch;
        e.totalQ = totalQ;
        e.numHeads = numHeads;
        e.headSize = headSize;
        e.headSizeRope = headSizeRope;
        e.numBlocks = numBlocks;
        e.blockSize = blockSize;
        e.maxBlocksPerSeq = maxBlocksPerSeq;
        e.dtypeCode = dtypeCode;
        e.usedCores = usedCores;
        std::memcpy(e.qLens, qLens, batch * sizeof(uint32_t));
        std::memcpy(e.kLens, kLens, batch * sizeof(uint32_t));
        e.dataSize = dataSize;
        e.wsSize = totalWsSize;
        std::memcpy(e.rawBytes, context->GetRawTilingData()->GetData(), dataSize);
        e.valid = true;
        nextSlot = (nextSlot + 1U) & 7U;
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

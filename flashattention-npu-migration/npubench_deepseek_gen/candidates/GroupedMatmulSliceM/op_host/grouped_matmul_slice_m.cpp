#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(GroupedMatmulSliceMTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, MTotal);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, groupCount);
    TILING_DATA_FIELD_DEF(uint32_t, tileM);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(GroupedMatmulSliceM, GroupedMatmulSliceMTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    GroupedMatmulSliceMTilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    const auto *gShape = context->GetInputShape(2);
    if (aShape == nullptr || bShape == nullptr || gShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aStorage = aShape->GetStorageShape();
    const auto &bStorage = bShape->GetStorageShape();
    const auto &gStorage = gShape->GetStorageShape();

    uint32_t MTotal = static_cast<uint32_t>(aStorage.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aStorage.GetDim(1));
    uint32_t N = static_cast<uint32_t>(bStorage.GetDim(2));
    uint32_t groupCount = static_cast<uint32_t>(gStorage.GetDim(0));

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();
    uint32_t totalWorkers = aicNum;

    // Hardware-aware tiling for pure-Cube AIC-only small-M MoE decode (avgM = 2 tokens/expert):
    // Shrink tileM so MatmulApiTiling allocates L1/L0B to large baseK/baseN, and widen tileN
    // (up to 1024) while keeping >= aicNum * 2 tiles for smooth wave balance across all 24 AICs.
    uint32_t avgM = (groupCount > 0) ? ((MTotal + groupCount - 1U) / groupCount) : MTotal;
    uint32_t tileM = 128U;
    if (avgM <= 16U) {
        tileM = std::min<uint32_t>(16U, MTotal);
    } else if (avgM <= 32U) {
        tileM = std::min<uint32_t>(32U, MTotal);
    } else {
        tileM = std::min<uint32_t>(128U, MTotal);
    }

    uint32_t estMTiles = std::max<uint32_t>(1U, groupCount * ((avgM + tileM - 1U) / tileM));
    uint32_t tileN = std::min<uint32_t>(128U, N);
    if (estMTiles == groupCount && groupCount >= 8U && N >= 2048U && (N % 2048U) == 0U &&
        (estMTiles * (N / 2048U) >= totalWorkers * 4U)) {
        // Power-of-2 tileN=2048 (e.g. w13 N=4096): halves IterateAll FixPipe drains & doubles L1 A reuse!
        tileN = 2048U;
    } else if (estMTiles == groupCount && groupCount >= 8U && N >= 1024U && (N % 256U) == 0U) {
        tileN = 1024U;
    } else {
        const uint32_t candTileN[4] = {1024U, 512U, 256U, 128U};
        for (uint32_t cN : candTileN) {
            if (cN <= N) {
                uint32_t nTilesEst = (N + cN - 1U) / cN;
                if (estMTiles * nTilesEst >= totalWorkers * 2U) {
                    tileN = cN;
                    break;
                }
            }
        }
    }
    uint32_t usedCores = aicNum;

    struct GmmCacheEntry {
        uint32_t MTotal = 0, K = 0, N = 0, tileM = 0, tileN = 0;
        TCubeTiling cubeTiling{};
        bool valid = false;
    };
    static thread_local GmmCacheEntry cache[16];
    static thread_local uint32_t nextSlot = 0U;

    bool hit = false;
    for (uint32_t i = 0; i < 16U; ++i) {
        if (cache[i].valid && cache[i].MTotal == MTotal && cache[i].K == K &&
            cache[i].N == N && cache[i].tileM == tileM && cache[i].tileN == tileN) {
            tiling.cubeTilingData = cache[i].cubeTiling;
            hit = true;
            break;
        }
    }
    if (!hit) {
        matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
        cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
        cubeTiling.SetOrgShape(MTotal, N, K);
        cubeTiling.SetShape(tileM, tileN, K);
        cubeTiling.SetBias(false);
        cubeTiling.SetBufferSpace(-1, -1, -1);

        if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
            return ge::GRAPH_FAILED;
        }
        cache[nextSlot] = {MTotal, K, N, tileM, tileN, tiling.cubeTilingData, true};
        nextSlot = (nextSlot + 1U) & 15U;
    }

    tiling.set_MTotal(MTotal);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_groupCount(groupCount);
    tiling.set_tileM(tileM);
    tiling.set_tileN(tileN);
    tiling.set_usedCores(usedCores);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *ws = context->GetWorkspaceSizes(1);
    if (ws != nullptr) {
        size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        ws[0] = sysWorkspaceSize + 16 * 1024 * 1024;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class GroupedMatmulSliceM : public OpDef {
public:
    explicit GroupedMatmulSliceM(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("groupList")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND});
        this->Output("c")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});

        this->AICore()
            .SetTiling(optiling::TilingFunc)
            .AddConfig("ascend910_93")
            .AddConfig("ascend910b");
    }
};
OP_ADD(GroupedMatmulSliceM);
} // namespace ops

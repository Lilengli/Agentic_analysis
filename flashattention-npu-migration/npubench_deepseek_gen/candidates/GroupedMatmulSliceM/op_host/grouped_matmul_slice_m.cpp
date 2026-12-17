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
    if (estMTiles == groupCount && groupCount >= 8U && N >= 1024U) {
        // Search strict 256-aligned tileN candidates so CFG_MDL always gets full baseN=256
        // large-packet L1 loading (avoiding odd 128-multiples like 1408 that kill MDL!),
        // and pick the candidate minimizing worst-case AIC column load with rotated nIdx.
        const uint32_t cand256[4] = {1024U, 768U, 512U, 256U};
        uint64_t bestWorstCols = UINT64_MAX;
        uint32_t bestTileN = std::min<uint32_t>(1024U, N);
        for (uint32_t cN : cand256) {
            if (cN > N) {
                continue;
            }
            uint32_t actualNTiles = (N + cN - 1U) / cN;
            if (estMTiles * actualNTiles < totalWorkers * 2U) {
                continue;
            }
            uint32_t tailCols = N - (actualNTiles - 1U) * cN;
            uint64_t coreCols[64] = {0};
            uint64_t gTile = 0;
            for (uint32_t g = 0; g < groupCount; ++g) {
                for (uint32_t r = 0; r < actualNTiles; ++r) {
                    uint32_t nIdx = (r + g) % actualNTiles;
                    uint32_t cols = (nIdx + 1U == actualNTiles) ? tailCols : cN;
                    coreCols[gTile % totalWorkers] += cols;
                    ++gTile;
                }
            }
            uint64_t worstCols = 0;
            for (uint32_t c = 0; c < totalWorkers && c < 64U; ++c) {
                if (coreCols[c] > worstCols) {
                    worstCols = coreCols[c];
                }
            }
            if (worstCols < bestWorstCols || (worstCols == bestWorstCols && cN > bestTileN)) {
                bestWorstCols = worstCols;
                bestTileN = cN;
            }
        }
        tileN = bestTileN;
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

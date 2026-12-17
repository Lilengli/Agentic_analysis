#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>

namespace optiling {

BEGIN_TILING_DATA_DEF(BasicMatmulTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, M);
    TILING_DATA_FIELD_DEF(uint32_t, K);
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, tileM);
    TILING_DATA_FIELD_DEF(uint32_t, tileN);
    TILING_DATA_FIELD_DEF(uint32_t, mTiles);
    TILING_DATA_FIELD_DEF(uint32_t, nTiles);
    TILING_DATA_FIELD_DEF(uint32_t, usedCores);
    TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BasicMatmul, BasicMatmulTilingData)

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    BasicMatmulTilingData tiling;
    const auto *aShape = context->GetInputShape(0);
    const auto *bShape = context->GetInputShape(1);
    if (aShape == nullptr || bShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto &aStorage = aShape->GetStorageShape();
    const auto &bStorage = bShape->GetStorageShape();
    uint32_t M = static_cast<uint32_t>(aStorage.GetDim(0));
    uint32_t K = static_cast<uint32_t>(aStorage.GetDim(1));
    uint32_t N = static_cast<uint32_t>(bStorage.GetDim(1));

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aicNum = ascendcPlatform.GetCoreNumAic();

    // Hardware-aware wave-balanced tiling for pure-Cube AIC-only execution:
    // Use power-of-2 / 128-friendly tileN for medium N (N=576->32, 1536->64, 4096->128)
    // and 64-aligned 1-wave tileN for wide N (7168->320, 8192->384) to maximize baseN & L2 burst.
    uint32_t tileM = std::min<uint32_t>(128U, M);
    uint32_t mTiles = (M + tileM - 1U) / tileM;
    uint32_t tileN = std::min<uint32_t>(128U, N);
    if (mTiles < aicNum) {
        if (N <= 128U) {
            tileN = N;
        } else {
            uint32_t targetNTiles = (aicNum + mTiles - 1U) / mTiles;
            uint32_t rawTileN = (N + targetNTiles - 1U) / targetNTiles;
            if (rawTileN >= 256U) {
                uint32_t alignedTileN = ((rawTileN + 63U) / 64U) * 64U;
                if (alignedTileN > 512U) {
                    alignedTileN = 512U;
                }
                tileN = std::min<uint32_t>(alignedTileN, N);
            } else if (rawTileN >= 96U) {
                tileN = std::min<uint32_t>(128U, N);
            } else if (rawTileN >= 48U) {
                tileN = std::min<uint32_t>(64U, N);
            } else {
                tileN = std::min<uint32_t>(32U, N);
            }
        }
    }
    uint32_t nTiles = (N + tileN - 1U) / tileN;
    uint32_t totalTiles = mTiles * nTiles;
    uint32_t usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTiles));

    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetShape(tileM, tileN, K);
    cubeTiling.SetBias(false);
    cubeTiling.SetBufferSpace(-1, -1, -1);

    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }

    tiling.set_M(M);
    tiling.set_K(K);
    tiling.set_N(N);
    tiling.set_tileM(tileM);
    tiling.set_tileN(tileN);
    tiling.set_mTiles(mTiles);
    tiling.set_nTiles(nTiles);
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
class BasicMatmul : public OpDef {
public:
    explicit BasicMatmul(const char *name) : OpDef(name)
    {
        this->Input("a")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND});
        this->Input("b")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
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
OP_ADD(BasicMatmul);
} // namespace ops

#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>
#include <cstring>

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
    TILING_DATA_FIELD_DEF(uint32_t, exactNMode);   // 1 = exact 24-AIC 1-wave non-uniform N partition
    TILING_DATA_FIELD_DEF(uint32_t, bigCoreN);     // cols for cores 0 .. bigCoreCount - 1
    TILING_DATA_FIELD_DEF(uint32_t, smallCoreN);   // cols for cores bigCoreCount .. usedCores - 1
    TILING_DATA_FIELD_DEF(uint32_t, bigCoreCount);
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

    uint32_t tileM = std::min<uint32_t>(128U, M);
    uint32_t mTiles = (M + tileM - 1U) / tileM;
    uint32_t tileN = std::min<uint32_t>(128U, N);
    uint32_t tilingShapeN = tileN;
    uint32_t nTiles = 1U;
    uint32_t usedCores = aicNum;
    uint32_t exactNMode = 0U;
    uint32_t bigCoreN = 0U;
    uint32_t smallCoreN = 0U;
    uint32_t bigCoreCount = 0U;

    if (mTiles == 1U && N >= aicNum * 64U && (N % 64U) == 0U) {
        // Exact 1-wave 24-AIC non-uniform N partition (zero idle cores, zero wave tail!):
        //   N=1536 -> 24x64
        //   N=4096 -> 16x192 + 8x128  (tilingShapeN=256 -> baseN=128!)
        //   N=7168 -> 16x320 + 8x256  (tilingShapeN=384 -> baseN=128!)
        //   N=8192 -> 16x384 + 8x256  (tilingShapeN=384 -> baseN=128!)
        uint32_t nBlocks64 = N / 64U;
        uint32_t lo = nBlocks64 / aicNum;
        uint32_t rem = nBlocks64 % aicNum;
        bigCoreCount = rem;
        smallCoreN = lo * 64U;
        bigCoreN = (rem > 0U) ? ((lo + 1U) * 64U) : smallCoreN;
        uint32_t maxCoreN = bigCoreN;

        exactNMode = 1U;
        tileN = maxCoreN;
        nTiles = aicNum;
        usedCores = aicNum;

        // Round tilingShapeN up to a multiple of 128 ONLY when maxCoreN >= 256 (e.g. 320->384 gives baseN=128
        // on proj_o = 0.98x!). For maxCoreN < 256 (e.g. 192 on proj_shared_w13), rounding 192->256 causes
        // MatmulApiTiling to pick baseN=256 > curN=192 (putting ALL 24 cores into slow tail path!).
        if (maxCoreN >= 256U) {
            uint32_t align128 = ((maxCoreN + 127U) / 128U) * 128U;
            tilingShapeN = std::min<uint32_t>(align128, N);
        } else {
            tilingShapeN = maxCoreN;
        }
    } else {
        if (mTiles < aicNum) {
            if (N <= 128U) {
                tileN = N;
            } else {
                uint32_t targetNTiles = (aicNum + mTiles - 1U) / mTiles;
                uint32_t rawTileN = (N + targetNTiles - 1U) / targetNTiles;
                if (rawTileN >= 128U) {
                    uint32_t align128 = ((rawTileN + 127U) / 128U) * 128U;
                    tileN = std::min<uint32_t>(std::min<uint32_t>(align128, 512U), N);
                } else if (rawTileN >= 64U) {
                    tileN = std::min<uint32_t>(64U, N);
                } else {
                    tileN = std::min<uint32_t>(32U, N);
                }
            }
        }
        tilingShapeN = tileN;
        nTiles = (N + tileN - 1U) / tileN;
        uint32_t totalTiles = mTiles * nTiles;
        usedCores = std::min<uint32_t>(aicNum, std::max<uint32_t>(1U, totalTiles));
    }

    // Cache the serialized raw tiling bytes (pure POD memcpy; never copy TCubeTiling/TilingDef structs
    // because TilingDef holds internal pointers to its own member fields!).
    struct RawTilingCacheEntry {
        uint32_t M = 0, K = 0, N = 0;
        uint32_t usedCores = 0;
        size_t dataSize = 0;
        uint8_t rawBytes[2048];
        bool valid = false;
    };
    static thread_local RawTilingCacheEntry cache[16];
    static thread_local uint32_t nextSlot = 0U;

    for (uint32_t i = 0; i < 16U; ++i) {
        if (cache[i].valid && cache[i].M == M && cache[i].K == K && cache[i].N == N &&
            cache[i].dataSize <= context->GetRawTilingData()->GetCapacity()) {
            std::memcpy(context->GetRawTilingData()->GetData(), cache[i].rawBytes, cache[i].dataSize);
            context->GetRawTilingData()->SetDataSize(cache[i].dataSize);
            context->SetBlockDim(cache[i].usedCores);
            size_t *ws = context->GetWorkspaceSizes(1);
            if (ws != nullptr) {
                size_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
                ws[0] = sysWorkspaceSize + 16 * 1024 * 1024;
            }
            return ge::GRAPH_SUCCESS;
        }
    }

    matmul_tiling::MatmulApiTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT16);
    cubeTiling.SetOrgShape(M, N, K);
    cubeTiling.SetShape(tileM, tilingShapeN, K);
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
    tiling.set_exactNMode(exactNMode);
    tiling.set_bigCoreN(bigCoreN);
    tiling.set_smallCoreN(smallCoreN);
    tiling.set_bigCoreCount(bigCoreCount);

    context->SetBlockDim(usedCores);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    size_t dataSize = tiling.GetDataSize();
    context->GetRawTilingData()->SetDataSize(dataSize);

    if (dataSize <= sizeof(cache[0].rawBytes)) {
        cache[nextSlot].M = M;
        cache[nextSlot].K = K;
        cache[nextSlot].N = N;
        cache[nextSlot].usedCores = usedCores;
        cache[nextSlot].dataSize = dataSize;
        std::memcpy(cache[nextSlot].rawBytes, context->GetRawTilingData()->GetData(), dataSize);
        cache[nextSlot].valid = true;
        nextSlot = (nextSlot + 1U) & 15U;
    }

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

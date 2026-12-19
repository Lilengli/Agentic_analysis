#include <dlfcn.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"

inline void *GetMultiOpApiFuncAddr(const char *apiName)
{
    void *addr = dlsym(RTLD_DEFAULT, apiName);
    if (addr != nullptr) {
        return addr;
    }
    return GetOpApiFuncAddr(apiName);
}

#define GetOpApiFuncAddr GetMultiOpApiFuncAddr

std::vector<at::Tensor> fused_swi_glu_dynamic_quant(at::Tensor x)
{
    int64_t m = x.size(0);
    int64_t inter = x.size(1) / 2;
    auto opts_i8 = torch::TensorOptions().dtype(torch::kChar).device(x.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat).device(x.device());
    at::Tensor y_q = torch::empty({m, inter}, opts_i8);
    at::Tensor scale = torch::empty({m}, opts_f32);

    EXEC_NPU_CMD(aclnnFusedSwiGluDynamicQuant, x, y_q, scale);
    return {y_q, scale};
}

at::Tensor fused_topk_weighted_add(at::Tensor x, at::Tensor weights, at::Tensor residual)
{
    at::Tensor y = torch::empty_like(residual);
    EXEC_NPU_CMD(aclnnFusedTopkWeightedAdd, x, weights, residual, y);
    return y;
}

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "Combined Agent-generated MoE fused ops (SwiGlu+DynQuant & TopKWeightedAdd)";
    m.def("fused_swi_glu_dynamic_quant", &fused_swi_glu_dynamic_quant, "");
    m.def("fused_topk_weighted_add", &fused_topk_weighted_add, "");
}

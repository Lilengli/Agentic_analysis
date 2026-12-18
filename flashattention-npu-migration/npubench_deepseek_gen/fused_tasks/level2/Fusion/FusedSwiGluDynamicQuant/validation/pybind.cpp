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

#undef GET_OP_API_FUNC
#define GET_OP_API_FUNC(apiName) \
    reinterpret_cast<GET_OP_API_FUNC_NAME(apiName)>(GetMultiOpApiFuncAddr(GET_OP_API_FUNC_STR(apiName)))

std::vector<at::Tensor> fused_add_rms_norm_dynamic_quant(
    at::Tensor x, at::Tensor residual, at::Tensor gamma, float epsilon)
{
    auto opts_i8 = torch::TensorOptions().dtype(torch::kChar).device(x.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat).device(x.device());
    at::Tensor y_q = torch::empty(x.sizes(), opts_i8);
    at::Tensor scale = torch::empty({x.size(0)}, opts_f32);
    at::Tensor r_out = torch::empty_like(x);

    EXEC_NPU_CMD(aclnnFusedAddRmsNormDynamicQuant, x, residual, gamma, epsilon, y_q, scale, r_out);
    return {y_q, scale, r_out};
}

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

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "Combined Agent-generated quantized fused ops";
    m.def("fused_add_rms_norm_dynamic_quant", &fused_add_rms_norm_dynamic_quant, "");
    m.def("fused_swi_glu_dynamic_quant", &fused_swi_glu_dynamic_quant, "");
}

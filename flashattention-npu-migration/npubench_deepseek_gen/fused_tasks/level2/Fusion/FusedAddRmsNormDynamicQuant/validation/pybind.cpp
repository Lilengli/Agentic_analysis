#include <torch/csrc/autograd/custom_function.h>
#include <torch/library.h>
#include "pytorch_npu_helper.hpp"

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

PYBIND11_MODULE(kernel_gen_ops, m) {
    m.doc() = "Agent-generated FusedAddRmsNormDynamicQuant op";
    m.def("fused_add_rms_norm_dynamic_quant", &fused_add_rms_norm_dynamic_quant, "");
}

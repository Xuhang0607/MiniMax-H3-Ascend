#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "aclrtlaunch_h3_qkv_norm_rope.h"

static void launch_b2(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw,
                      torch::Tensor cos, torch::Tensor sin,
                      torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out, double eps) {
    c10_npu::NPUGuard guard(qkv.device());
    int64_t S = qkv.size(-2);
    uint32_t blockDim = 40;
    auto stream = c10_npu::getCurrentNPUStream(qkv.device().index()).stream(true);
    ACLRT_LAUNCH_KERNEL(h3_qkv_norm_rope)(
        blockDim, stream,
        qkv.data_ptr(), qw.data_ptr(), kw.data_ptr(), cos.data_ptr(), sin.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
        static_cast<uint32_t>(S), static_cast<float>(eps));
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_qkv_norm_rope_bnsd(
    torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin, double eps) {
    TORCH_CHECK(qkv.is_contiguous() && qw.is_contiguous() && kw.is_contiguous() && cos.is_contiguous() && sin.is_contiguous(), "all inputs must be contiguous");
    TORCH_CHECK(qkv.dtype() == torch::kBFloat16, "qkv must be bfloat16");
    int64_t S = qkv.size(-2);
    TORCH_CHECK(qkv.size(-1) == 21504, "qkv last dim must be 21504");
    auto opts = qkv.options();
    auto q_out = torch::empty({1, 56, S, 128}, opts);
    auto k_out = torch::empty({1, 56, S, 128}, opts);
    auto v_out = torch::empty({1, 56, S, 128}, opts);
    if (S > 0) launch_b2(qkv, qw, kw, cos, sin, q_out, k_out, v_out, eps);
    return {q_out, k_out, v_out};
}

void fused_qkv_norm_rope_bnsd_out(
    torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, torch::Tensor cos, torch::Tensor sin,
    torch::Tensor q_out, torch::Tensor k_out, torch::Tensor v_out, double eps) {
    TORCH_CHECK(qkv.is_contiguous() && qw.is_contiguous() && kw.is_contiguous() && cos.is_contiguous() && sin.is_contiguous(), "all inputs must be contiguous");
    TORCH_CHECK(qkv.dtype() == torch::kBFloat16, "qkv must be bfloat16");
    int64_t S = qkv.size(-2);
    TORCH_CHECK(qkv.size(-1) == 21504, "qkv last dim must be 21504");
    if (S > 0) launch_b2(qkv, qw, kw, cos, sin, q_out, k_out, v_out, eps);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_qkv_norm_rope_bnsd", &fused_qkv_norm_rope_bnsd, "Fused QKV Split+RMSNorm+RoPE+BNSD");
    m.def("fused_qkv_norm_rope_bnsd_out", &fused_qkv_norm_rope_bnsd_out, "Fused QKV Split+RMSNorm+RoPE+BNSD (prealloc)");
}

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "aclrtlaunch_h3_mod_norm.h"
#include <vector>
#include <tuple>

static void launch_2a(
    torch::Tensor x, torch::Tensor y, torch::Tensor norm_w,
    torch::Tensor gate, torch::Tensor scale, torch::Tensor shift,
    torch::Tensor x_out, torch::Tensor h_out,
    const std::vector<std::tuple<int64_t, int64_t, int64_t>>& segments,
    double eps) {
    c10_npu::NPUGuard guard(x.device());
    int64_t S = x.size(-2);
    uint32_t mod_is_fp32 = (gate.dtype() == torch::kFloat32) ? 1u : 0u;
    uint32_t num_segs = static_cast<uint32_t>(segments.size());
    uint64_t s[12] = {0};
    for (size_t i = 0; i < segments.size(); ++i) {
        uint64_t a = static_cast<uint64_t>(std::get<0>(segments[i]));
        uint64_t b = static_cast<uint64_t>(std::get<1>(segments[i]));
        uint64_t r = static_cast<uint64_t>(std::get<2>(segments[i]));
        s[i] = (a & 0xFFFFFULL) | ((b & 0xFFFFFULL) << 20) | ((r & 0xFFFFULL) << 40);
    }
    uint32_t blockDim = 40;
    auto stream = c10_npu::getCurrentNPUStream(x.device().index()).stream(true);
    ACLRT_LAUNCH_KERNEL(h3_mod_norm)(
        blockDim, stream,
        x.data_ptr(), y.data_ptr(), norm_w.data_ptr(),
        gate.data_ptr(), scale.data_ptr(), shift.data_ptr(),
        x_out.data_ptr(), h_out.data_ptr(),
        static_cast<uint32_t>(S), static_cast<float>(eps),
        mod_is_fp32, num_segs,
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
}

torch::Tensor fused_gate_add_rms_norm_mod(
    torch::Tensor x, torch::Tensor y, torch::Tensor norm_w,
    torch::Tensor gate, torch::Tensor scale, torch::Tensor shift,
    std::vector<std::tuple<int64_t, int64_t, int64_t>> segments,
    double eps) {
    TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && norm_w.is_contiguous(), "x, y, norm_w must be contiguous");
    TORCH_CHECK(gate.is_contiguous() && scale.is_contiguous() && shift.is_contiguous(), "gate, scale, shift must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16 && norm_w.dtype() == torch::kBFloat16, "x, y, norm_w must be bfloat16");
    TORCH_CHECK(gate.dtype() == scale.dtype() && gate.dtype() == shift.dtype(), "gate, scale, shift must share dtype");
    TORCH_CHECK(gate.dtype() == torch::kFloat32 || gate.dtype() == torch::kBFloat16, "gate/scale/shift must be float32 or bfloat16");
    TORCH_CHECK(x.size(-1) == 5376 && y.size(-1) == 5376 && norm_w.numel() == 5376, "hidden dim must be 5376");
    TORCH_CHECK(x.sizes() == y.sizes(), "x and y shapes must match");
    TORCH_CHECK(segments.size() <= 12, "max 12 segments supported");
    TORCH_CHECK(x.data_ptr() != y.data_ptr(), "x and y must not alias");
    auto h_out = torch::empty_like(x);
    if (x.size(-2) > 0 && !segments.empty()) {
        launch_2a(x, y, norm_w, gate, scale, shift, x, h_out, segments, eps);
    }
    return h_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_gate_add_rms_norm_mod", &fused_gate_add_rms_norm_mod, "Fused GateAdd + RMSNorm + ScaleShiftMod");
}

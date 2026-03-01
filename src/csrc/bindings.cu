#include <torch/extension.h>
#include <vector>

// Forward declaration of the CUDA launcher
void launch_titan_core(at::Tensor input, at::Tensor edges, at::Tensor output);

/**
 * Titan Binding: run_inference
 * Standardized 4-argument signature for Project Titan
 */
at::Tensor titan_inference_binding(
    at::Tensor x, 
    at::Tensor edge_index, 
    at::Tensor edge_attr, 
    at::Tensor edge_ts) 
{
    // Ensure tensors are on the correct device (CUDA)
    auto options = torch::TensorOptions().device(x.device()).dtype(x.dtype());
    auto output = torch::zeros({x.size(0), 33}, options);

    // Trigger the ST-GAT math
    launch_titan_core(x, edge_index, output);
    
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_inference", &titan_inference_binding, "Titan V11 Relational Inference (CUDA)");
}
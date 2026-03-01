#include <cuda_runtime.h>
#include <iostream>
#include <cmath>

__global__ void linear_leaky_relu_kernel(
    const float* input, 
    const float* weight, 
    const float* bias,   
    float* output, 
    int batch_size, 
    int in_features, 
    int out_features,
    float negative_slope) 
{
    int row = blockIdx.x * blockDim.x + threadIdx.x; // batch index
    int col = blockIdx.y * blockDim.y + threadIdx.y; // output feature index

    if (row < batch_size && col < out_features) {
        float val = bias[col];
        for (int i = 0; i < in_features; ++i) {
            val += input[row * in_features + i] * weight[i * out_features + col];
        }
        
        if (negative_slope >= 0.0f) {
            output[row * out_features + col] = val > 0 ? val : val * negative_slope;
        } else {
            output[row * out_features + col] = val;
        }
    }
}

// Sigmoid kernel for the final probability output
__global__ void sigmoid_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

extern "C" void launch_model_inference(
    float* d_input, float* d_out_probs,
    int batch_size, int input_dim,
    float* d_w1, float* d_b1, // Layer 1 (128 units)
    float* d_w2, float* d_b2, // Layer 2 (64 units)
    float* d_w3, float* d_b3, // Layer 3 (32 units)
    float* d_out_w, float* d_out_b // Output layer (1 unit)
) {
    float *d_h1, *d_h2, *d_h3, *d_logits;
    
    cudaMalloc(&d_h1, batch_size * 128 * sizeof(float));
    cudaMalloc(&d_h2, batch_size * 64 * sizeof(float));
    cudaMalloc(&d_h3, batch_size * 32 * sizeof(float));
    cudaMalloc(&d_logits, batch_size * 1 * sizeof(float));

    dim3 block(16, 16);
    
    dim3 grid1((batch_size + 15) / 16, (128 + 15) / 16);
    linear_leaky_relu_kernel<<<grid1, block>>>(d_input, d_w1, d_b1, d_h1, batch_size, input_dim, 128, 0.01f);

    dim3 grid2((batch_size + 15) / 16, (64 + 15) / 16);
    linear_leaky_relu_kernel<<<grid2, block>>>(d_h1, d_w2, d_b2, d_h2, batch_size, 128, 64, 0.01f);

    dim3 grid3((batch_size + 15) / 16, (32 + 15) / 16);
    linear_leaky_relu_kernel<<<grid3, block>>>(d_h2, d_w3, d_b3, d_h3, batch_size, 64, 32, 0.01f);

    dim3 grid4((batch_size + 15) / 16, (1 + 15) / 16);
    linear_leaky_relu_kernel<<<grid4, block>>>(d_h3, d_out_w, d_out_b, d_logits, batch_size, 32, 1, -1.0f);

    // Apply Sigmoid to the raw logits to get probabilities
    dim3 grid_sig((batch_size * 1 + 255) / 256);
    sigmoid_kernel<<<grid_sig, 256>>>(d_logits, d_out_probs, batch_size * 1);

    cudaDeviceSynchronize();

    cudaFree(d_h1);
    cudaFree(d_h2);
    cudaFree(d_h3);
    cudaFree(d_logits);
}

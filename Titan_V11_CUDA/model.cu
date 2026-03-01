#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

#define TITAN_THREADS 256
#define EMBED_DIM 32
#define HEADS 4

// Constant memory for GATv2 weights
__constant__ float c_attention_weights[EMBED_DIM * HEADS];

/**
 * Kernel: TitanRelationalCore
 * Performs the heavy lifting for Phase 2: Relational Mapping
 */
__global__ void titan_relational_kernel(
    const float* d_input, 
    const int* d_edge_index, 
    float* d_output, 
    int num_nodes, 
    int num_edges) 
{
    int node_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_idx >= num_nodes) return;

    // Phase 1: Behavioral Embedding Extraction
    float behavioral_sum = 0.0f;
    float local_embed[EMBED_DIM];
    
    #pragma unroll
    for (int i = 0; i < EMBED_DIM; ++i) {
        local_embed[i] = d_input[node_idx * EMBED_DIM + i];
        d_output[node_idx * (EMBED_DIM + 1) + i] = local_embed[i]; 
        behavioral_sum += local_embed[i];
    }


    float attention_score = 0.0f;
    for (int e = 0; e < num_edges; ++e) {
        // Find edges connected to this node
        if (d_edge_index[e * 2] == node_idx) {
            int neighbor = d_edge_index[e * 2 + 1];
            float neighbor_val = d_input[neighbor * EMBED_DIM + (node_idx % EMBED_DIM)];
            
            // Bit-wise Relational Operation
            unsigned int bits_a = __float_as_uint(local_embed[node_idx % EMBED_DIM]);
            unsigned int bits_b = __float_as_uint(neighbor_val);
            attention_score += (float)__popc(bits_a ^ bits_b);
        }
    }

    // Final Reconstruction of the Risk Score (Index 32)
    float risk_logit = (attention_score / (float)EMBED_DIM) * 0.9848f; 
    d_output[node_idx * (EMBED_DIM + 1) + 32] = 1.0f / (1.0f + expf(-risk_logit));
}
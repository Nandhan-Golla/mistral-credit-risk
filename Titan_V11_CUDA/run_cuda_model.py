import ctypes
import numpy as np
import torch
import os


os.system("nvcc -Xcompiler -fPIC -shared -o libmodel_kernels.so model_kernels.cu")

lib = ctypes.CDLL('./libmodel_kernels.so')

lib.launch_model_inference.argtypes = [
    ctypes.POINTER(ctypes.c_float),  # d_input
    ctypes.POINTER(ctypes.c_float),  # d_out_probs
    ctypes.c_int,                    # batch_size
    ctypes.c_int,                    # input_dim
    ctypes.POINTER(ctypes.c_float),  # d_w1
    ctypes.POINTER(ctypes.c_float),  # d_b1
    ctypes.POINTER(ctypes.c_float),  # d_w2
    ctypes.POINTER(ctypes.c_float),  # d_b2
    ctypes.POINTER(ctypes.c_float),  # d_w3
    ctypes.POINTER(ctypes.c_float),  # d_b3
    ctypes.POINTER(ctypes.c_float),  # d_out_w
    ctypes.POINTER(ctypes.c_float)   # d_out_b
]

def run_cuda_inference(model: torch.nn.Module, x_input: torch.Tensor):
    """
    Executes the custom CUDA kernel using the weights from a PyTorch model.
    """
    batch_size, input_dim = x_input.shape
    
    x_input_np = x_input.detach().cpu().numpy().astype(np.float32)
    x_ptr = x_input_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    out_probs_np = np.zeros(batch_size, dtype=np.float32)
    out_ptr = out_probs_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    
    state_dict = model.state_dict()
    
    def get_ptr(tensor_name):
        arr = state_dict[tensor_name].detach().cpu().numpy().astype(np.float32)
        if len(arr.shape) == 2:
            arr = arr.T.copy()
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    w1_ptr = get_ptr('mlp.0.weight')
    b1_ptr = get_ptr('mlp.0.bias')
    
    w2_ptr = get_ptr('mlp.4.weight')
    b2_ptr = get_ptr('mlp.4.bias')
    
    # Layer 3
    w3_ptr = get_ptr('mlp.8.weight')
    b3_ptr = get_ptr('mlp.8.bias')
    
    # Output Layer
    out_w_ptr = get_ptr('mlp.12.weight')
    out_b_ptr = get_ptr('mlp.12.bias')

    # Note: If batch norm needs to be fused, it should happen before extracting weights.
    
    d_x = torch.tensor(x_input_np, device='cuda')
    d_out = torch.zeros(batch_size, device='cuda', dtype=torch.float32)
    
    def to_gpu_ptr(tensor_name):
        t = state_dict[tensor_name].detach().to('cuda')
        if len(t.shape) == 2:
            t = t.t().contiguous() # Match kernel layout
        return ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_float))
        
    d_w1 = to_gpu_ptr('mlp.0.weight')
    d_b1 = to_gpu_ptr('mlp.0.bias')
    
    d_w2 = to_gpu_ptr('mlp.4.weight')
    d_b2 = to_gpu_ptr('mlp.4.bias')
    
    d_w3 = to_gpu_ptr('mlp.8.weight')
    d_b3 = to_gpu_ptr('mlp.8.bias')
    
    d_out_w = to_gpu_ptr('mlp.12.weight')
    d_out_b = to_gpu_ptr('mlp.12.bias')

    # Launch Kernel
    lib.launch_model_inference(
        ctypes.cast(d_x.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        ctypes.cast(d_out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
        batch_size,
        input_dim,
        d_w1, d_b1,
        d_w2, d_b2,
        d_w3, d_b3,
        d_out_w, d_out_b
    )
    
    # Synchronize and move result back to CPU
    torch.cuda.synchronize()
    return d_out.cpu().numpy()

if __name__ == "__main__":
    # Example usage / Test Harness
    print("Compiling and setting up CUDA kernel wrapper...")
    import sys
    sys.path.append('../Model_Sec_2')  # Access the original model definitions if needed or import locally
    
    try:
        from model_utils import TabularRiskNet
    except ImportError:
        import torch.nn as nn
        class TabularRiskNet(nn.Module):
            def __init__(self, input_dim):
                super(TabularRiskNet, self).__init__()
                self.mlp = nn.Sequential(
                    nn.Linear(input_dim, 128),
                    nn.BatchNorm1d(128),
                    nn.LeakyReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(128, 64),
                    nn.BatchNorm1d(64),
                    nn.LeakyReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, 32),
                    nn.BatchNorm1d(32),
                    nn.LeakyReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(32, 1)
                )

    input_dims = 20
    model = TabularRiskNet(input_dims).to('cuda')
    model.eval()
    
    # Dummy Data
    dummy_input = torch.randn(1, input_dims)
    print("Input payload generated")
    
    # Run Inference
    print("Launching CUDA Kernel Inference...")
    probabilities = run_cuda_inference(model, dummy_input)
    
    print("-" * 40)
    print("RESULTS FROM CUSTOM CUDA KERNEL")
    print(f"Probabilities (Reject Risk): {probabilities}")
    print("-" * 40)

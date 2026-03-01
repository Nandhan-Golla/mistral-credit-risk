#!/bin/bash
set -e

# Run the python script to generate the skeleton
echo "1. Generating C++ Skeleton via TorchScript..."
uv run python export_v4_skeleton.py

# Run the build script
echo "2. Compiling Native C++ training core..."
uv run bash build_titan_v4.sh

# Get torch path and link
TORCH_PATH=$(uv run python -c "import torch; import os; print(os.path.dirname(torch.__file__))")
export LD_LIBRARY_PATH="$TORCH_PATH/lib:$LD_LIBRARY_PATH"

# Run the training bin
echo "3. Executing C++ Training Loop on CPU..."
./titan_v4_bin "Dataset 1/train_u6lujuX_CVtuZ9i.csv"

# Run inference test
echo "4. Testing Inference Execution..."
uv run python test_v4.py

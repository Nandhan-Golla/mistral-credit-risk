#!/bin/bash
set -e

TORCH_PATH=$(uv run python -c "import torch; import os; print(os.path.dirname(torch.__file__))")
INCLUDE_1=$(uv run python -c "import torch.utils.cpp_extension; print(torch.utils.cpp_extension.include_paths()[0])")
INCLUDE_2=$(uv run python -c "import torch.utils.cpp_extension; print(torch.utils.cpp_extension.include_paths()[1])")

echo "Building Titan V4 C++ Binary..."
g++ -O3 -std=c++17 \
    src/csrc/c_parser_v4.c \
    src/csrc/titan_v4.cpp \
    -I"$INCLUDE_1" -I"$INCLUDE_2" \
    -L"$TORCH_PATH/lib" -ltorch -ltorch_cpu -lc10 \
    -D_GLIBCXX_USE_CXX11_ABI=1 \
    -pthread \
    -o titan_v4_bin

echo "Build complete. Executable: ./titan_v4_bin"
export LD_LIBRARY_PATH="$TORCH_PATH/lib:$LD_LIBRARY_PATH"
echo "You can run it with:"
echo "LD_LIBRARY_PATH=\$LD_LIBRARY_PATH ./titan_v4_bin '/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv'"

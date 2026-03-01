#!/bin/bash
set -e

# Compile the C++ program
g++ -O3 -std=c++17 main.cpp \
  -I./onnxruntime-linux-x64-1.17.1/include \
  -L./onnxruntime-linux-x64-1.17.1/lib \
  -lonnxruntime \
  -Wl,-rpath=./onnxruntime-linux-x64-1.17.1/lib \
  -o onnx_infer

echo "Compilation successful. Run with ./onnx_infer"

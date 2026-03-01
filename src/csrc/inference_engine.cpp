#include <torch/script.h>
#include <torch/extension.h>
#include <iostream>
#include <memory>
#include <vector>
#include <future>

struct TitanInferenceEngine {
    torch::jit::script::Module module;

    TitanInferenceEngine(const std::string& model_path) {
        try {
            module = torch::jit::load(model_path);
            module.eval();
            std::cout << "[Titan] LibTorch Engine Loaded Successfully.\n";
        } catch (const c10::Error& e) {
            std::cerr << "Error loading the model\n";
        }
    }

    torch::Tensor execute_strike(torch::Tensor x, torch::Tensor edge_index, torch::Tensor edge_attr, torch::Tensor timestamps) {
        std::vector<torch::jit::IValue> inputs = {x, edge_index, edge_attr, timestamps};
        return module.forward(inputs).toTensor();
    }
};

std::unique_ptr<TitanInferenceEngine> titan_engine;

void initialize_engine(std::string path) {
    titan_engine = std::make_unique<TitanInferenceEngine>(path);
}

torch::Tensor concurrent_inference(torch::Tensor x, torch::Tensor edge_index, torch::Tensor edge_attr, torch::Tensor timestamps) {
    // Spawns a C++ thread to execute the neural network natively
    auto future_result = std::async(std::launch::async, [&]() {
        return titan_engine->execute_strike(x, edge_index, edge_attr, timestamps);
    });
    return future_result.get();
}

PYBIND11_MODULE(finaccess_inference, m) {
    m.def("init_engine", &initialize_engine, "Load the TorchScript model");
    m.def("run_inference", &concurrent_inference, "Execute concurrent C++ inference");
}
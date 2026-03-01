#include <iostream>
#include <vector>
#include <cmath>
#include <onnxruntime_cxx_api.h>

int main(int argc, char* argv[]) {
    try {
        // Initialize the ONNX Runtime environment
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "CreditRiskInference");

        // Set session options
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        // Load the model
        const char* model_path = "../credit_risk_model.onnx";
        Ort::Session session(env, model_path, session_options);

        // Define input/output names
        // based on the python export script "input" / "output"
        const char* input_names[] = {"input"};
        const char* output_names[] = {"output"};

        // Create a dummy input of 20 float features (shape: 1x20)
        // These values represent preprocessed features
        std::vector<float> input_tensor_values(20, 0.5f); 
        std::vector<int64_t> input_node_dims = {1, 20};

        auto memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info, 
            input_tensor_values.data(), 
            input_tensor_values.size(), 
            input_node_dims.data(), 
            input_node_dims.size()
        );

        // Execute inference
        std::cout << "Running ONNX inference..." << std::endl;
        auto output_tensors = session.Run(
            Ort::RunOptions{nullptr}, 
            input_names, 
            &input_tensor, 
            1, 
            output_names, 
            1
        );

        // Retrieve the output
        float* floatarr = output_tensors.front().GetTensorMutableData<float>();
        
        // Output from model is a single raw logit (from BCEWithLogitsLoss logic)
        // We apply sigmoid to get probability
        float logit = floatarr[0];
        float probability = 1.0f / (1.0f + std::exp(-logit));

        std::cout << "----------------------------------------" << std::endl;
        std::cout << "C++ ONNX INFERENCE RESULT" << std::endl;
        std::cout << "Model Output Probability (Reject Risk): " << probability << std::endl;
        if (probability > 0.5f) {
            std::cout << "Prediction -> Risk Flag: 1 (Reject)" << std::endl;
        } else {
            std::cout << "Prediction -> Risk Flag: 0 (Approve)" << std::endl;
        }
        std::cout << "----------------------------------------" << std::endl;

    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime Exception: " << e.what() << std::endl;
        return -1;
    } catch (const std::exception& e) {
        std::cerr << "Standard Exception: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}

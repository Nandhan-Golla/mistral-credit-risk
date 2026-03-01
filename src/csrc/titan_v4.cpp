#include <torch/torch.h>
#include <torch/script.h>
#include <iostream>
#include <vector>
#include "c_parser_v4.h"

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_train_csv>\n";
        return 1;
    }

    std::cout << "-> Phase 1: High-Speed C Multi-threaded Parsing...\n";
    ParsedData* data = parse_csv_c(argv[1], 8); // 8 threads
    if (!data) {
        std::cerr << "Failed to parse CSV!\n";
        return 1;
    }

    std::cout << "Parsed " << data->n_rows << " rows with " << data->n_cols << " features.\n";

    // Load into LibTorch Tensors directly skipping Python GIL
    auto options_x = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor x_train = torch::from_blob(data->features, {data->n_rows, data->n_cols}, options_x).clone();
    torch::Tensor y_train = torch::from_blob(data->labels, {data->n_rows, 1}, options_x).clone();

    // Free the C buffers
    free_parsed_data(data);

    // Class Weighting (blindness fix)
    float pos_weight_val = (float)(y_train.size(0) - y_train.sum().item<float>()) / (y_train.sum().item<float>() + 1e-5f);
    torch::Tensor pos_weight = torch::tensor({pos_weight_val});

    std::cout << "-> Phase 2: Loading TorchScript Skeleton Architecture...\n";
    torch::jit::script::Module model;
    try {
        model = torch::jit::load("titan_v4_skeleton.pt");
    } catch (const c10::Error& e) {
        std::cerr << "Error loading titan_v4_skeleton.pt\n";
        return -1;
    }

    // Need to extract parameters into a vector for AdamW
    std::vector<at::Tensor> params;
    for (const auto& p : model.parameters()) {
        params.push_back(p);
    }
    
    torch::optim::AdamW optimizer(params, torch::optim::AdamWOptions(1e-3).weight_decay(1e-2));
    
    // BCEWithLogitsLoss
    auto criterion = torch::nn::BCEWithLogitsLoss(torch::nn::BCEWithLogitsLossOptions().pos_weight(pos_weight));

    std::cout << "-> Phase 3: Native LibTorch Multi-threaded Execution (Titan V4)...\n";
    
    // Empty tensors for initial behavioral training
    torch::Tensor empty_edge_index = torch::zeros({2, 0}, torch::kLong);
    torch::Tensor empty_edge_attr = torch::zeros({0, 1}, torch::kFloat32);
    torch::Tensor empty_edge_ts = torch::zeros({0, 1}, torch::kFloat32);

    model.train();
    for (int epoch = 0; epoch < 250; ++epoch) {
        optimizer.zero_grad();
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(x_train);
        inputs.push_back(empty_edge_index);
        inputs.push_back(empty_edge_attr);
        inputs.push_back(empty_edge_ts);

        torch::Tensor out = model.forward(inputs).toTensor();
        
        // Extract logit output (col 32)
        torch::Tensor logits = out.slice(1, 32, 33);
        torch::Tensor loss = criterion(logits, y_train);
        
        loss.backward();
        optimizer.step();

        if (epoch % 50 == 0) {
            std::cout << "Epoch [" << epoch << "/250], Loss: " << loss.item<float>() << "\n";
        }
    }

    std::cout << "-> Phase 4: Exporting Trained C++ Native Binary (titan_v4_trained.pt)...\n";
    model.eval();
    try {
        model.save("titan_v4_trained.pt");
        std::cout << "[SUCCESS] Saved C++ trained titan_v4_trained.pt\n";
    } catch (const c10::Error& e) {
        std::cerr << "Error saving the model\n" << e.msg() << "\n";
        return 1;
    }

    return 0;
}

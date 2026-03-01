#include <torch/extension.h>
#include <torch/script.h>
#include <vector>
#include <string>
#include <iostream>

void train_jit(std::string model_path, torch::Tensor x_train, torch::Tensor y_train, torch::Tensor edge_index, torch::Tensor edge_attr, int epochs, std::string save_path) {
    std::cout << "[Titan V4] Loading TorchScript Skeleton from " << model_path << "...\n";
    torch::jit::script::Module model;
    try {
        model = torch::jit::load(model_path);
    } catch (const c10::Error& e) {
        std::cerr << "Error loading " << model_path << ": " << e.msg() << "\n";
        return;
    }

    x_train = x_train.to(torch::kFloat32);
    y_train = y_train.to(torch::kFloat32);
    
    std::vector<at::Tensor> params;
    for (const auto& p : model.parameters()) {
        params.push_back(p);
    }
    
    torch::optim::AdamW optimizer(params, torch::optim::AdamWOptions(1e-3).weight_decay(1e-4));
    
    // Set PyTorch CPU thread optimization
    int num_threads = at::get_num_threads();
    std::cout << "[Titan V4] Utilizing " << num_threads << " ATen OS-level Threads for Deep/Wide Execution.\n";
    at::set_num_threads(num_threads);
    
    float pos_weight_val = (float)(y_train.size(0) - y_train.sum().item<float>()) / (y_train.sum().item<float>() + 1e-5f);
    torch::Tensor pos_weight = torch::tensor({pos_weight_val});
    auto criterion = torch::nn::BCEWithLogitsLoss(torch::nn::BCEWithLogitsLossOptions().pos_weight(pos_weight));

    torch::Tensor empty_edge_ts = torch::zeros({0, 1}, torch::kFloat32);

    {
        pybind11::gil_scoped_release no_gil;
        model.train();
        for (int epoch = 0; epoch < epochs; ++epoch) {
            optimizer.zero_grad();
            
            // Step LR Scheduler (Decay by 0.5 every 100 epochs)
            if (epoch > 0 && epoch % 100 == 0) {
                for (auto& group : optimizer.param_groups()) {
                    auto options = static_cast<torch::optim::AdamWOptions*>(&group.options());
                    options->lr(options->lr() * 0.5);
                }
            }
        
        std::vector<torch::jit::IValue> inputs;
        inputs.push_back(x_train);
        inputs.push_back(edge_index);
        inputs.push_back(edge_attr);
        inputs.push_back(empty_edge_ts);

        torch::Tensor out = model.forward(inputs).toTensor();
        torch::Tensor logits = out.slice(1, out.size(1) - 1, out.size(1));
        torch::Tensor loss = criterion(logits, y_train);
        
        loss.backward();
        optimizer.step();

        if (epoch % 50 == 0 || epoch == epochs - 1) {
            std::cout << "[Node] Epoch [" << epoch << "/" << epochs << "], Loss: " << loss.item<float>() << "\n";
        }
    }
    } // End of GIL release scope

    std::cout << "[Titan V4] Exporting Trained Graph to " << save_path << "...\n";
    model.eval();
    try {
        model.save(save_path);
    } catch (const c10::Error& e) {
        std::cerr << "Error saving the model to " << save_path << "\n";
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("train_jit", &train_jit, "Train JIT Model via Native C++ Multithreading");
}

import os
import torch
import pandas as pd
from src.core.data_pipeline import TabularDataOrchestrator
from src.core.models.dynamic_graph_tf import DynamicGraphGAT

def export_intelligent_gat_brain(csv_path, weights_path="titan_weights.pth"):
    print("==================================================")
    print(" THE FORGE: INTELLIGENT C++ COMPILATION          ")
    print("==================================================\n")
    
    # 1. Feature Alignment Protocol
    orchestrator = TabularDataOrchestrator()
    # Fit once to lock the 24-feature schema
    x_train, _ = orchestrator.process_csv(csv_path, is_training=True)
    num_features = x_train.shape[1]

    # 2. Initialize Architecture
    model = DynamicGraphGAT(node_features=num_features, edge_features=1)
    
    # 3. Inject Trained Intelligence
    if os.path.exists(weights_path):
        print(f"-> Injecting learned weights from {weights_path}...")
        model.load_state_dict(torch.load(weights_path))
    else:
        print(f"[WARNING] {weights_path} not found! Compiling a BLANK brain.")

    model.eval()

    # 4. COMPILATION: Use Scripting instead of Tracing to avoid GAT errors
    print("-> Scripting Titan Engine for Relational Logic...")
    try:
        # Scripting preserves the GAT internal methods that tracing loses
        scripted_model = torch.jit.script(model)
        scripted_model.save("titan_graph_engine.pt")
        print(f"\n[SUCCESS] Intelligent Engine forged for {num_features} features.")
    except Exception as e:
        print(f"\n[FATAL] Scripting failed: {e}")

if __name__ == "__main__":
    TRAIN_CSV = "/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv"
    export_intelligent_gat_brain(TRAIN_CSV)
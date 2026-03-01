import argparse
import torch
from src.core.data_pipeline import TabularDataOrchestrator
import finaccess_v4
import finaccess_inference
import os

def train(csv_path):
    print(f"-> Starting training pipeline for {csv_path}")
    orch = TabularDataOrchestrator()
    x_train, y_train, edge_index, edge_attr = orch.process_csv(csv_path, is_training=True)
    
    # 1. Generate Skeleton
    print(f"-> Generating C++ TorchScript Skeleton for {x_train.size(1)} features...")
    import subprocess
    subprocess.run(["python", "export_v4_skeleton.py", str(x_train.size(1))])
    
    # 2. Run the C++ extension module for training + export
    print("-> Handing off to Native C++ Execution Core...")
    print(f"   [Knowledge Graph] Nodes: {x_train.size(0)} | Edges: {edge_index.size(1)}")
    finaccess_v4.train_jit("titan_v4_skeleton.pt", x_train, y_train, edge_index, edge_attr, 250, "titan_v4_native.pt")
    
def test(csv_path, train_csv_path):
    print(f"-> Starting inference pipeline for {csv_path}")
    if not os.path.exists("titan_v4_native.pt"):
        print("[ERROR] You must --train first to generate titan_v4_native.pt!")
        return

    orch = TabularDataOrchestrator()
    # Fit encoder schemas first on train data to ensure identical 24-feature output
    orch.process_csv(train_csv_path, is_training=True)
    x_test, y_test, edge_index, edge_attr = orch.process_csv(csv_path, is_training=False)
    
    # We use the existing finaccess_inference for C++ multithreaded execution
    finaccess_inference.init_engine("titan_v4_native.pt")
    
    empty_edge_ts = torch.zeros((0, 1), dtype=torch.float)

    print("-> Striking via C++ Multi-threaded Inference Core...")
    print(f"   [Knowledge Graph] Test Nodes: {x_test.size(0)} | Test Edges: {edge_index.size(1)}")
    unified_out = finaccess_inference.run_inference(
        x_test, edge_index, edge_attr, empty_edge_ts
    )
    
    risk_scores = torch.sigmoid(unified_out[:, -1:])
    accuracy = ((risk_scores > 0.5).float() == y_test).float().mean()
    print(f"\n==================================================")
    print(f" TITAN V4 HYBRID PRODUCTION ACCURACY (C++): {accuracy.item()*100:.2f}%")
    print(f"==================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Titan V4 Hybrid Execution CLI")
    parser.add_argument("--train", type=str, help="Path to training CSV (e.g., 'Dataset 1/train_XYZ.csv')", default=None)
    parser.add_argument("--test", type=str, help="Path to test CSV (e.g., 'Dataset 1/test_XYZ.csv')", default=None)
    parser.add_argument("--train_csv", type=str, default="/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv", help="Training set required for schema matching when inferring")
    
    args = parser.parse_args()
    
    if args.train:
        train(args.train)
    if args.test:
        test(args.test, args.train_csv)
    
    if not args.train and not args.test:
        parser.print_help()

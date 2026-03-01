import torch
from src.core.data_pipeline import TabularDataOrchestrator
import finaccess_inference

def test_inference(test_csv):
    print("-> Loading Titan V4 from C++...")
    finaccess_inference.init_engine("titan_v4_trained.pt")

    orchestrator = TabularDataOrchestrator()
    orchestrator.process_csv("/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv", is_training=True)
    x_test, y_test = orchestrator.process_csv(test_csv, is_training=False)

    empty_edge_index = torch.zeros((2, 0), dtype=torch.long)
    empty_edge_attr = torch.zeros((0, 1), dtype=torch.float)
    empty_edge_ts = torch.zeros((0, 1), dtype=torch.float)

    print("-> Striking via C++ Multi-threaded Inference...")
    unified_out = finaccess_inference.run_inference(
        x_test, empty_edge_index, empty_edge_attr, empty_edge_ts
    )

    risk_scores = torch.sigmoid(unified_out[:, 32:])
    accuracy = ((risk_scores > 0.5).float() == y_test).float().mean()

    print(f"\n==================================================")
    print(f" TITAN V4 PRODUCTION ACCURACY (C++): {accuracy.item()*100:.2f}%")
    print(f"==================================================")

if __name__ == "__main__":
    TEST = "/home/hari/Core/Netrik/Dataset 1/test_Y3wMUE5_7gLdaTN.csv"
    test_inference(TEST)

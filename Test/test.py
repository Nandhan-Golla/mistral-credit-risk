import time
import torch
import pandas as pd
import numpy as np
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import accuracy_score, classification_report
from src.core.data_pipeline import TabularDataOrchestrator
import finaccess_inference 

def execute_titan_unified_test(test_csv_path, train_csv_path):
    print("==================================================")
    print(" TITAN ENGINE: UNIFIED PHASE 1 & 2 EXECUTION     ")
    print("==================================================\n")
    
    # --- 1. FEATURE ALIGNMENT & DATA INTAKE ---
    # We fit on the training data to lock the 24-feature schema
    orchestrator = TabularDataOrchestrator()
    print("-> Synchronizing Feature Schema (24-dim)...")
    orchestrator.process_csv(train_csv_path, is_training=True) 
    
    # Process the actual test set
    x, y_true = orchestrator.process_csv(test_csv_path, is_training=False)
    df_raw = pd.read_csv(test_csv_path)

    # --- 2. RELATIONAL GRAPH FORGE ---
    # Capturing co-borrower/transaction patterns as required
    print(f"-> Forging Relational Adjacency for {len(df_raw)} applicants...")
    knn = kneighbors_graph(x.numpy(), n_neighbors=5, mode='distance')
    coo = knn.tocoo()
    edge_index = torch.stack([torch.tensor(coo.row, dtype=torch.long), 
                              torch.tensor(coo.col, dtype=torch.long)], dim=0)
    # Temporal weight calculation for recency
    edge_attr = torch.tensor(1.0 / (coo.data + 1e-5), dtype=torch.float).view(-1, 1)
    edge_ts = torch.zeros((edge_index.size(1), 1), dtype=torch.float)

    # --- 3. MULTI-THREADED C++ INFERENCE ---
    print("-> Engaging C++ LibTorch Engine (ST-GAT Logic)...")
    finaccess_inference.init_engine("titan_graph_engine.pt")
    
    start_time = time.time()
    with torch.no_grad():
        unified_output = finaccess_inference.run_inference(x, edge_index, edge_attr, edge_ts)
        # Applying Sigmoid to the 33rd column (Risk Logit)
        relational_scores = torch.sigmoid(unified_output[:, 32:]).numpy()
        embeddings = unified_output[:, :32].numpy()
    inf_time = time.time() - start_time

    # --- 4. PERFORMANCE EVALUATION ---
    y_pred = (relational_scores > 0.5).astype(int)
    y_true_np = y_true.numpy().astype(int)

    print("\n==================================================")
    print(" PHASE 1 & 2 PERFORMANCE METRICS                 ")
    print("==================================================")
    print(f"C++ Parallel Latency       : {inf_time:.4f}s")
    print(f"Model Accuracy (Test Set)  : {accuracy_score(y_true_np, y_pred):.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_true_np, y_pred, target_names=['Denied (N)', 'Approved (Y)']))
    
    # --- 5. PHASE-SPECIFIC OUTPUTS ---
    results_df = pd.DataFrame({
        'Loan_ID': df_raw['Loan_ID'],
        'Phase1_Behavioral_Embedding': embeddings.tolist(),
        'Phase2_Relational_Risk_Score': relational_scores.flatten()
    })

    print("\n--- Phase 1 Output Preview (Embeddings) ---")
    print(results_df[['Loan_ID', 'Phase1_Behavioral_Embedding']].head(3).to_string(index=False))
    
    print("\n--- Phase 2 Output Preview (Relational Risk) ---")
    print(results_df[['Loan_ID', 'Phase2_Relational_Risk_Score']].head(5).to_string(index=False))
    
    # Saving results for Phase 3 RL Fusion
    results_df.to_csv("titan_unified_outputs.csv", index=False)
    print(f"\n[MISSION SUCCESS] Unified outputs saved to 'titan_unified_outputs.csv'.")

if __name__ == "__main__":
    TRAIN_CSV = "/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv"
    TEST_CSV = "/home/hari/Core/Netrik/Dataset 1/test_Y3wMUE5_7gLdaTN.csv"
    execute_titan_unified_test(TEST_CSV, TRAIN_CSV)
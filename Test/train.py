import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.neighbors import kneighbors_graph
from src.core.data_pipeline import TabularDataOrchestrator
from src.core.models.dynamic_graph_tf import DynamicGraphGAT

def train_titan_brain(csv_path, epochs=300):
    orchestrator = TabularDataOrchestrator()
    # 1. Align Features (Ensuring the 24-feature schema)
    x, y = orchestrator.process_csv(csv_path, is_training=True) 
    
    # 2. CLASS WEIGHTING: Fixes the "Worst" report by forcing the model to see 'Approved' cases
    num_pos = torch.sum(y)
    num_neg = len(y) - num_pos
    pos_weight = (num_neg / (num_pos + 1e-5)).to(torch.float32)

    # 3. GRAPH FORGE: Mandatory Relational Adjacency
    print(f"-> Forging Training Graph Adjacency...")
    knn = kneighbors_graph(x.numpy(), n_neighbors=5, mode='distance')
    coo = knn.tocoo()
    edge_index = torch.stack([torch.tensor(coo.row, dtype=torch.long), 
                              torch.tensor(coo.col, dtype=torch.long)], dim=0)
    edge_attr = torch.tensor(1.0 / (coo.data + 1e-5), dtype=torch.float).view(-1, 1)
    edge_ts = torch.zeros((edge_index.size(1), 1))

    # 4. INITIALIZE ST-GAT
    model = DynamicGraphGAT(node_features=x.shape[1], edge_features=1)
    
    # STABILITY FIX: Use LogitsLoss and AdamW to break the 0.77 loss floor
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.AdamW(model.parameters(), lr=0.011, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=15)

    print(f"==================================================")
    print(f" PHASE 1 & 2: THE CRUCIBLE (TRAINING {epochs} EPOCHS)")
    print(f"==================================================\n")

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # Unified [Batch, 33] Output
        output = model(x, edge_index, edge_attr, edge_ts)
        risk_logits = output[:, 32:] 
        
        loss = criterion(risk_logits, y)
        loss.backward()
        
        # Prevent Gradient Explosion
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step(loss)
        
        if epoch % 20 == 0 or epoch == epochs - 1:
            curr_lr = optimizer.param_groups[0]['lr']
            print(f"   Epoch {epoch:03d}/{epochs} | Loss: {loss.item():.6f} | LR: {curr_lr:.6f}")

    # 5. LOCK INTELLIGENCE
    torch.save(model.state_dict(), "titan_weights.pth")
    print(f"\n[SUCCESS] Intelligence locked into 'titan_weights.pth'.")

if __name__ == "__main__":
    # --- THIS PART EXECUTES THE SCRIPT ---
    DATA_PATH = "/home/hari/Core/Netrik/Dataset 1/train_u6lujuX_CVtuZ9i.csv"
    
    try:
        user_epochs = int(input("Enter Training Intensity (Epochs, e.g., 300): ") or "300")
    except ValueError:
        user_epochs = 300
        
    train_titan_brain(DATA_PATH, epochs=user_epochs)
import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(0.3)

    def forward(self, x):
        res = x
        x = self.drop1(self.act1(self.ln1(self.fc1(x))))
        x = self.drop2(self.act2(self.ln2(self.fc2(x))))
        return x + res

class TitanV4(nn.Module):
    def __init__(self, node_features: int):
        super().__init__()
        
        # 1. Wide Pathway (Directly connects features to risk head)
        self.wide_path = nn.Sequential(
            nn.Linear(node_features, 32),
            nn.LayerNorm(32),
            nn.GELU()
        )
        
        # 2. Deep Pathway (ResNet for behavioral extraction)
        self.deep_entry = nn.Sequential(
            nn.Linear(node_features, 64),
            nn.LayerNorm(64),
            nn.GELU()
        )
        self.res1 = ResidualBlock(64)
        self.res2 = ResidualBlock(64)
        self.deep_exit = nn.Linear(64, 64)
        
        # 3. GAT 8-Headed Pathway
        self.relational_gat = GATv2Conv(64, 16, heads=8, edge_dim=1, concat=False) # Outputs 16
        
        # 4. Hybrid Risk Head (Wide + Deep/Graph Fusion)
        self.risk_head = nn.Sequential(
            nn.Dropout(0.5), # Strong regularization before final extraction
            nn.Linear(32 + 16, 32), # Wide(32) + Graph(16)
            nn.GELU(),
            nn.LayerNorm(32),
            nn.Dropout(0.5),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, edge_ts: torch.Tensor):
        # Wide Path Processing
        x_wide = self.wide_path(x)
        
        # Deep Path Processing
        x_deep = self.deep_entry(x)
        x_deep = self.res1(x_deep)
        x_deep = self.res2(x_deep)
        x_deep = self.deep_exit(x_deep)
        
        # Graph Relational Processing
        x_rel = self.relational_gat(x_deep, edge_index, edge_attr=edge_attr)
        
        # Fusion
        x_fused = torch.cat([x_wide, x_rel], dim=-1)
        
        logits = self.risk_head(x_fused)
        
        # Returns 49-dim [x_fused(48) + logits(1)]
        return torch.cat([x_fused, logits], dim=-1)

if __name__ == "__main__":
    import sys
    # Dynamically accept the feature dimension size
    dim = int(sys.argv[1]) if len(sys.argv) > 1 else 31 # 31 is the new orchestrated size
    model = TitanV4(dim)
    model.eval()
    scripted_model = torch.jit.script(model)
    scripted_model.save("titan_v4_skeleton.pt")
    print(f"Hybrid Skeleton generated at titan_v4_skeleton.pt [Dims: {dim}]")

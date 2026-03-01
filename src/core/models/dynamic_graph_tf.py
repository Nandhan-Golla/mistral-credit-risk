import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class TimeEncoder(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.linear = nn.Linear(1, out_channels)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Mandatory temporal modeling via Fourier feature mapping
        freqs = self.linear(t)
        return torch.cos(freqs)

class DynamicGraphGAT(nn.Module):
    def __init__(self, node_features: int, edge_features: int, hidden_channels: int = 64, heads: int = 4):
        super().__init__()
        # 1. Temporal Injection Layer
        self.time_encoder = TimeEncoder(out_channels=edge_features)
        
        # 2. Multi-head GAT (Spatio-Temporal Fusion)
        # Captures relational dependencies between applicants
        self.conv1 = GATConv(
            in_channels=node_features, 
            out_channels=hidden_channels, 
            heads=heads, 
            edge_dim=edge_features * 2,
            dropout=0.6 
        )
        
        # 3. Relational Aggregator
        self.conv2 = GATConv(
            in_channels=hidden_channels * heads, 
            out_channels=hidden_channels, 
            heads=1, 
            concat=False, 
            edge_dim=edge_features * 2,
            dropout=0.6,
            add_self_loops=False
        )

        # 4. Phase 1: Behavioral Embedding Head
        self.dense_refinement = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.LayerNorm(hidden_channels * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_channels * 2, 32) # Standardized 32-dim Embedding
        )

        # 5. Phase 2: Relational Risk Score Head
        # Outputs raw logits for numerical stability with BCEWithLogitsLoss
        self.risk_head = nn.Sequential(
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, 1) 
        )

    @torch.jit.export
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, edge_timestamps: torch.Tensor) -> torch.Tensor:
        # Step A: Temporal Data Fusion
        time_embeddings = self.time_encoder(edge_timestamps)
        temporal_edge_attr = torch.cat([edge_attr, time_embeddings], dim=-1)
        
        # Step B: Relational Attention Passes
        x = F.elu(self.conv1(x, edge_index, edge_attr=temporal_edge_attr))
        x = F.elu(self.conv2(x, edge_index, edge_attr=temporal_edge_attr))
        
        # Step C: Generate Behavioral Embeddings (Output A)
        embeddings = self.dense_refinement(x)
        
        # Step D: Generate Relational Risk Logits (Output B)
        risk_logits = self.risk_head(embeddings)
        
        # THE C++ SYNC: Final [N, 33] Unified Tensor
        # First 32 columns are Behavioral; 33rd column is Relational Risk Logit
        return torch.cat([embeddings, risk_logits], dim=-1)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class RelationalGAT(nn.Module):
    def __init__(self, num_node_features, hidden_channels=64, out_channels=32, heads=4):
        super(RelationalGAT, self).__init__()
        
        # Layer 1: Multi-head attention. 
        # 'heads=4' means 4 parallel attention mechanisms dissecting the relationships simultaneously.
        self.conv1 = GATConv(
            in_channels=num_node_features, 
            out_channels=hidden_channels, 
            heads=heads, 
            edge_dim=1, # We are passing the transaction weight from C++ as a 1D edge attribute
            dropout=0.6
        )
        
        # Layer 2: Output layer. 
        # We collapse the heads back to 1 and prepare to output the final risk embeddings.
        self.conv2 = GATConv(
            in_channels=hidden_channels * heads, 
            out_channels=out_channels, 
            heads=1, 
            concat=False, 
            edge_dim=1,
            dropout=0.6, 
            add_self_loops=False
        )

    def forward(self, x, edge_index, edge_attr=None, return_attention_weights=False):
        """
        x: Node features (e.g., Age, Income) -> Shape: [num_nodes, num_features]
        edge_index: The connections (Source -> Target) -> Shape: [2, num_edges]
        edge_attr: The relational weights (Transaction amounts) -> Shape: [num_edges, 1]
        """

        # First attention pass
        x = F.dropout(x, p=0.6, training=self.training)
        x = F.elu(self.conv1(x, edge_index, edge_attr=edge_attr))
        
        # Second attention pass
        x = F.dropout(x, p=0.6, training=self.training)
        
        # THE XAI STRIKE: If requested, we extract the raw mathematical attention weights
        if return_attention_weights:
            x, attention_weights = self.conv2(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
            return x, attention_weights
        
        # Standard forward pass
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        return x
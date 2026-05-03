import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

class SPGNN(nn.Module):
    def __init__(self, in_channels=2, hidden_channels=64, out_channels=3):
        super(SPGNN, self).__init__()
        self.embedding = nn.Linear(in_channels, hidden_channels)

        self.conv1 = TransformerConv(hidden_channels, hidden_channels)
        self.conv2 = TransformerConv(hidden_channels, hidden_channels)
        
        self.fc1 = nn.Linear(hidden_channels * 3, hidden_channels)
        self.fc2 = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, s_idx, t_idx):
        h = self.embedding(x)
        
        h = self.conv1(h, edge_index).relu()
        h_g = self.conv2(h, edge_index).relu() 
        
        h_vs = h_g[s_idx].repeat(h_g.size(0), 1) # Repeating start node features for all nodes
        h_vt = h_g[t_idx].repeat(h_g.size(0), 1) # Repeating end node features for all nodes
        
        h_query = torch.cat([h_g, h_vs, h_vt], dim=-1) 
        out = self.fc1(h_query).relu()
        out = self.fc2(out)
        
        return F.log_softmax(out, dim=1)
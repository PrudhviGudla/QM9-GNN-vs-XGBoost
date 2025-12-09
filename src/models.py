import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU, Dropout
from torch_geometric.nn import GCNConv, GINConv, GATv2Conv, SAGEConv, GINEConv, global_mean_pool, global_add_pool

# ------------------------------------------------------------------
# 1. GCN (Graph Convolutional Network)
# ------------------------------------------------------------------
class GCN(torch.nn.Module):
    def __init__(self, input_dim=12, hidden_dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.lin_out = Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return self.lin_out(x)

# ------------------------------------------------------------------
# 2. GraphSAGE (Graph SAmple And aggreGatE)
# ------------------------------------------------------------------
class GraphSAGE(torch.nn.Module):
    def __init__(self, input_dim=12, hidden_dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.convs.append(SAGEConv(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))
        self.lin_out = Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return self.lin_out(x)

# ------------------------------------------------------------------
# 3. GAT (Graph Attention Network)
# ------------------------------------------------------------------
class GAT(torch.nn.Module):
    def __init__(self, input_dim=12, hidden_dim=64, num_layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        head_dim = hidden_dim // heads

        # We use concat=True to keep the embedding rich (64-dim)
        self.convs.append(GATv2Conv(input_dim, head_dim, heads=heads, concat=True))
        for _ in range(num_layers - 1):
            self.convs.append(GATv2Conv(hidden_dim, head_dim, heads=heads, concat=True))
        self.lin_out = Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return self.lin_out(x)

# ------------------------------------------------------------------
# 4. GIN (Graph Isomorphism Network)
# ------------------------------------------------------------------
class GIN(torch.nn.Module):
    def __init__(self, input_dim=12, hidden_dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()

        for _ in range(num_layers):
            mlp = Sequential(
                Linear(input_dim if _ == 0 else hidden_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU()
            )
            self.convs.append(GINConv(mlp))

        self.lin_out = Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv in self.convs:
            x = conv(x, edge_index)
            # ReLU is inside MLP
            x = F.dropout(x, p=self.dropout, training=self.training)
        # Sum Pooling for GIN
        x = global_add_pool(x, batch)
        return self.lin_out(x)

# ------------------------------------------------------------------
# 5. GINE (Graph Isomorphism Network with Edges)
# ------------------------------------------------------------------
class GINE(torch.nn.Module):
    def __init__(self, input_dim=12, edge_dim=4, hidden_dim=64, num_layers=3, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.convs = torch.nn.ModuleList()
        self.node_proj = Linear(input_dim, hidden_dim)

        for _ in range(num_layers):
            mlp = Sequential(
                Linear(hidden_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU()
            )
            self.convs.append(GINEConv(mlp, edge_dim=edge_dim))

        self.lin_out = Linear(hidden_dim, 1)

    def forward(self, data):
        x, edge_index, edge_attr, batch = data.x, data.edge_index, data.edge_attr, data.batch

        # Initial Projection
        x = self.node_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        for conv in self.convs:
            x = conv(x, edge_index, edge_attr=edge_attr)
            # ReLU is inside MLP
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Sum Pooling for GINE
        x = global_add_pool(x, batch)
        return self.lin_out(x)

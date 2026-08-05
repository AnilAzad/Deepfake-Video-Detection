import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize_adj(edge_index, num_nodes, add_self_loops=True):
    """Returns normalized adjacency (D^-1/2 A D^-1/2)"""
    device = edge_index.device
    if add_self_loops:
        loops = torch.arange(0, num_nodes, device=device)
        self_idx = torch.stack([loops, loops], dim=0)
        edge_index = torch.cat([edge_index, self_idx], dim=1)

    row, col = edge_index
    deg = torch.bincount(row, minlength=num_nodes).float()
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0.0
    values = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return row, col, values


class SparseGraphConv(nn.Module):
    """Basic graph convolution layer"""

    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=bias)

    def forward(self, x, edge_index):
        N = x.size(0)
        row, col, values = normalize_adj(edge_index, N)
        x_trans = self.lin(x)
        m = x_trans[col] * values.unsqueeze(1)
        out = torch.zeros_like(x_trans)
        out = out.index_add(0, row, m)
        return out


class GlobalAttentionPool(nn.Module):
    """Attention-based global pooling (per-graph softmax)."""

    def __init__(self, in_dim, hidden_dim=64):
        super().__init__()
        self.att = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x, batch):
        device = x.device
        num_graphs = int(batch.max().item()) + 1 if batch is not None else 1
        scores = self.att(x).squeeze(-1)
        exp_scores = torch.exp(scores - scores.max())  # numerical stability
        sums = torch.zeros((num_graphs,), device=device).index_add(0, batch, exp_scores)
        weights = exp_scores / (sums[batch] + 1e-9)
        g = torch.zeros((num_graphs, x.size(1)), device=device)
        g = g.index_add(0, batch, x * weights.unsqueeze(1))
        return g


class GNNClassifier(nn.Module):
    """
    Graph Neural Network for Deepfake Detection.
    Uses three SparseGraphConv layers + attention pooling + MLP classifier.
    """

    def __init__(self, in_dim=7, hidden_dims=[128, 128, 256], num_classes=2, dropout=0.2):
        super().__init__()
        dims = [in_dim] + hidden_dims
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        for i in range(len(hidden_dims)):
            self.layers.append(SparseGraphConv(dims[i], dims[i + 1]))
            self.norms.append(nn.BatchNorm1d(dims[i + 1]))

        self.dropout = nn.Dropout(dropout)
        self.readout = GlobalAttentionPool(hidden_dims[-1])

        # Classifier head
        self.fc = nn.Sequential(
            nn.Linear(hidden_dims[-1], 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x, edge_index, batch=None):
        h = x
        for conv, norm in zip(self.layers, self.norms):
            h_in = h
            h = conv(h, edge_index)
            h = F.relu(h)
            # normalize only if batch large enough
            if h.dim() == 2 and h.size(0) > 1:
                h = norm(h)
            h = self.dropout(h)
            if h_in.shape == h.shape:
                h = h + h_in  # residual

        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)

        g = self.readout(h, batch)
        logits = self.fc(g)
        return logits

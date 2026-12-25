from __future__ import annotations
"""Selected ProteinMPNN encoder/decoder symbols for the single production path.

Extracted at symbol level from the local implementation; state-dict names and
operations are retained for official checkpoint compatibility.
"""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

def gather_edges(edges: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    index = neighbors.unsqueeze(-1).expand(-1, -1, -1, edges.size(-1))
    return torch.gather(edges, 2, index)

def gather_nodes(nodes: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    flattened = neighbors.reshape(neighbors.shape[0], -1).unsqueeze(-1).expand(-1, -1, nodes.size(-1))
    gathered = torch.gather(nodes, 1, flattened)
    return gathered.reshape(*neighbors.shape, nodes.size(-1))

def cat_neighbors_nodes(nodes: torch.Tensor, edges: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
    return torch.cat([edges, gather_nodes(nodes, neighbors)], dim=-1)

class PositionWiseFeedForward(nn.Module):
    def __init__(self, hidden: int, feedforward: int):
        super().__init__()
        self.W_in = nn.Linear(hidden, feedforward)
        self.W_out = nn.Linear(feedforward, hidden)
        self.act = nn.GELU()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.W_out(self.act(self.W_in(values)))

class PositionalEncodings(nn.Module):
    def __init__(self, embeddings: int, max_relative_feature: int = 32):
        super().__init__()
        self.max_relative_feature = max_relative_feature
        self.linear = nn.Linear(2 * max_relative_feature + 2, embeddings)

    def forward(self, offset: torch.Tensor, same_chain: torch.Tensor) -> torch.Tensor:
        clipped = torch.clamp(offset + self.max_relative_feature, 0, 2 * self.max_relative_feature)
        indices = clipped * same_chain + (1 - same_chain) * (2 * self.max_relative_feature + 1)
        return self.linear(F.one_hot(indices.long(), 2 * self.max_relative_feature + 2).float())

class EncLayer(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1, scale: int = 30):
        super().__init__()
        self.scale = scale
        self.dropout1, self.dropout2, self.dropout3 = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(dropout)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(num_hidden), nn.LayerNorm(num_hidden), nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.W11 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W12 = nn.Linear(num_hidden, num_hidden)
        self.W13 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, nodes: torch.Tensor, edges: torch.Tensor, neighbors: torch.Tensor,
                node_mask: torch.Tensor, attend_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        neighbor_state = cat_neighbors_nodes(nodes, edges, neighbors)
        center = nodes.unsqueeze(-2).expand(-1, -1, neighbor_state.size(-2), -1)
        messages = self.W3(self.act(self.W2(self.act(self.W1(torch.cat([center, neighbor_state], -1))))))
        delta = torch.sum(messages * attend_mask.unsqueeze(-1), -2) / self.scale
        nodes = self.norm1(nodes + self.dropout1(delta))
        nodes = self.norm2(nodes + self.dropout2(self.dense(nodes))) * node_mask.unsqueeze(-1)
        neighbor_state = cat_neighbors_nodes(nodes, edges, neighbors)
        center = nodes.unsqueeze(-2).expand(-1, -1, neighbor_state.size(-2), -1)
        edge_delta = self.W13(self.act(self.W12(self.act(self.W11(torch.cat([center, neighbor_state], -1))))))
        return nodes, self.norm3(edges + self.dropout3(edge_delta))

class DecLayer(nn.Module):
    def __init__(self, num_hidden: int, num_in: int, dropout: float = 0.1, scale: int = 30):
        super().__init__()
        self.scale = scale
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(num_hidden), nn.LayerNorm(num_hidden)
        self.W1 = nn.Linear(num_hidden + num_in, num_hidden)
        self.W2 = nn.Linear(num_hidden, num_hidden)
        self.W3 = nn.Linear(num_hidden, num_hidden)
        self.act = nn.GELU()
        self.dense = PositionWiseFeedForward(num_hidden, num_hidden * 4)

    def forward(self, nodes: torch.Tensor, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        center = nodes.unsqueeze(-2).expand(-1, -1, context.size(-2), -1)
        messages = self.W3(self.act(self.W2(self.act(self.W1(torch.cat([center, context], -1))))))
        nodes = self.norm1(nodes + self.dropout1(torch.sum(messages, -2) / self.scale))
        nodes = self.norm2(nodes + self.dropout2(self.dense(nodes)))
        return nodes * mask.unsqueeze(-1)

class ProteinFeatures(nn.Module):
    def __init__(self, edge_features: int, node_features: int, num_positional_embeddings: int = 16,
                 num_rbf: int = 16, top_k: int = 48, augment_eps: float = 0.0):
        super().__init__()
        self.top_k, self.augment_eps, self.num_rbf = top_k, augment_eps, num_rbf
        self.embeddings = PositionalEncodings(num_positional_embeddings)
        self.edge_embedding = nn.Linear(num_positional_embeddings + num_rbf * 25, edge_features, bias=False)
        self.norm_edges = nn.LayerNorm(edge_features)

    def _dist(self, coordinates: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pair_mask = mask[:, None] * mask[:, :, None]
        distance = pair_mask * torch.sqrt(torch.sum((coordinates[:, None] - coordinates[:, :, None]) ** 2, -1) + 1e-6)
        maximum = distance.max(-1, keepdim=True).values
        adjusted = distance + (1.0 - pair_mask) * maximum
        return torch.topk(adjusted, min(self.top_k, coordinates.shape[1]), dim=-1, largest=False)

    def _rbf(self, distance: torch.Tensor) -> torch.Tensor:
        centers = torch.linspace(2.0, 22.0, self.num_rbf, device=distance.device).view(1, 1, 1, -1)
        return torch.exp(-((distance.unsqueeze(-1) - centers) / (20.0 / self.num_rbf)) ** 2)

    def _pair_rbf(self, first: torch.Tensor, second: torch.Tensor, neighbors: torch.Tensor) -> torch.Tensor:
        distance = torch.sqrt(torch.sum((first[:, :, None] - second[:, None]) ** 2, -1) + 1e-6)
        return self._rbf(gather_edges(distance.unsqueeze(-1), neighbors).squeeze(-1))

    def forward(self, coordinates: torch.Tensor, mask: torch.Tensor, residue_index: torch.Tensor,
                chain_labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.augment_eps > 0:
            coordinates = coordinates + self.augment_eps * torch.randn_like(coordinates)
        n_atom, ca_atom, c_atom, o_atom = coordinates.unbind(-2)
        b, c = ca_atom - n_atom, c_atom - ca_atom
        cb_atom = -0.58273431 * torch.cross(b, c, dim=-1) + 0.56802827 * b - 0.54067466 * c + ca_atom
        neighbor_distance, neighbors = self._dist(ca_atom, mask)
        pairs = (
            (n_atom, n_atom), (c_atom, c_atom), (o_atom, o_atom), (cb_atom, cb_atom),
            (ca_atom, n_atom), (ca_atom, c_atom), (ca_atom, o_atom), (ca_atom, cb_atom),
            (n_atom, c_atom), (n_atom, o_atom), (n_atom, cb_atom),
            (cb_atom, c_atom), (cb_atom, o_atom), (o_atom, c_atom),
            (n_atom, ca_atom), (c_atom, ca_atom), (o_atom, ca_atom), (cb_atom, ca_atom),
            (c_atom, n_atom), (o_atom, n_atom), (cb_atom, n_atom),
            (c_atom, cb_atom), (o_atom, cb_atom), (c_atom, o_atom),
        )
        radial = [self._rbf(neighbor_distance)]
        radial.extend(self._pair_rbf(first, second, neighbors) for first, second in pairs)
        offset = gather_edges((residue_index[:, :, None] - residue_index[:, None]).unsqueeze(-1), neighbors).squeeze(-1)
        same_chain = gather_edges((chain_labels[:, :, None] == chain_labels[:, None]).long().unsqueeze(-1), neighbors).squeeze(-1)
        edges = torch.cat([self.embeddings(offset, same_chain), *radial], dim=-1)
        return self.norm_edges(self.edge_embedding(edges)), neighbors

class ProteinMPNNCore(nn.Module):
    def __init__(self, num_letters: int = 21, node_features: int = 128, edge_features: int = 128,
                 hidden_dim: int = 128, num_encoder_layers: int = 3, num_decoder_layers: int = 3,
                 vocab: int = 21, k_neighbors: int = 48, augment_eps: float = 0.0, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.features = ProteinFeatures(node_features, edge_features, top_k=k_neighbors, augment_eps=augment_eps)
        self.W_e = nn.Linear(edge_features, hidden_dim)
        self.W_s = nn.Embedding(vocab, hidden_dim)
        self.encoder_layers = nn.ModuleList([EncLayer(hidden_dim, hidden_dim * 2, dropout) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList([DecLayer(hidden_dim, hidden_dim * 3, dropout) for _ in range(num_decoder_layers)])
        self.W_out = nn.Linear(hidden_dim, num_letters)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def encode(self, coordinates: torch.Tensor, sequence: torch.Tensor, mask: torch.Tensor,
               residue_index: torch.Tensor, chain_labels: torch.Tensor) -> torch.Tensor:
        """Return the final decoder residue states."""
        edges, neighbors = self.features(coordinates, mask, residue_index, chain_labels)
        nodes = torch.zeros((*edges.shape[:2], edges.shape[-1]), device=edges.device)
        edges = self.W_e(edges)
        attend = mask.unsqueeze(-1) * gather_nodes(mask.unsqueeze(-1), neighbors).squeeze(-1)
        for layer in self.encoder_layers:
            nodes, edges = layer(nodes, edges, neighbors, mask, attend)
        sequence_state = self.W_s(sequence)
        sequence_edges = cat_neighbors_nodes(sequence_state, edges, neighbors)
        encoder_edges = cat_neighbors_nodes(
            nodes, cat_neighbors_nodes(torch.zeros_like(sequence_state), edges, neighbors), neighbors
        )
        length = neighbors.shape[1]
        visibility = (1.0 - torch.eye(length, device=nodes.device)).unsqueeze(0).expand(
            neighbors.shape[0], -1, -1
        )
        visible_neighbors = torch.gather(visibility, 2, neighbors).unsqueeze(-1)
        encoder_context = (1.0 - visible_neighbors) * encoder_edges
        decoded = nodes
        for layer in self.decoder_layers:
            decoder_context = cat_neighbors_nodes(decoded, sequence_edges, neighbors)
            decoded = layer(
                decoded, visible_neighbors * decoder_context + encoder_context, mask
            )
        return decoded

def load_official_checkpoint(model: ProteinMPNNCore, path: str | Path) -> tuple[list[str], list[str]]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    target = model.state_dict()
    missing, unexpected = set(target) - set(state), set(state) - set(target)
    allowed_unused_readout = {name for name in target if name.startswith("W_out.")}
    if not missing.issubset(allowed_unused_readout) or unexpected:
        raise ValueError(f"incompatible ProteinMPNN checkpoint; missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for name, value in state.items():
        if tuple(value.shape) != tuple(target[name].shape):
            raise ValueError(f"ProteinMPNN checkpoint shape mismatch for {name}")
        target[name] = value
    model.load_state_dict(target, strict=True)
    return sorted(missing), []


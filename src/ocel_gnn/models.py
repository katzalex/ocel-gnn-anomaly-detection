"""
models.py — Heterogeneous GAT Autoencoder (primary architecture) and
homogeneous GAT / GCN link-prediction baselines for OCEL process graphs.

Key architectural properties:
  - Default **directed MLP edge decoder** ``MLP([z_src || z_tgt || z_src * z_tgt])``
    distinguishes chronological direction (``A -> B`` vs. ``B -> A``), preventing
    reversed-edge false positives inherent to symmetric dot-product decoding.
  - Explicit per-layer channel tracking + LayerNorm + Dropout for arbitrary
    ``num_layers >= 1`` and ``heads >= 1``.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from .graph_builder import FOLLOWS_EDGE_TYPE


def create_hetero_gat_autoencoder(
    metadata: Tuple[Any, Any],
    *,
    num_event_numeric_features: int,
    vocab_sizes: Dict[str, int],
    embedding_dims: Dict[str, int],
    hidden_channels: int = 64,
    out_channels: int = 64,
    num_layers: int = 2,
    heads: int = 2,
    dropout: float = 0.15,
    decoder_type: str = "directed_mlp",
) -> Any:
    """Instantiate a ``HeteroGATAutoencoder`` (requires PyTorch + PyG)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, HeteroConv

    class HeteroGATAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder_type = decoder_type
            self.dropout = dropout

            self.activity_emb = nn.Embedding(
                vocab_sizes["activity"],
                embedding_dims["activity"],
                padding_idx=vocab_sizes["activity"] - 1,
            )
            self.resource_emb = nn.Embedding(
                vocab_sizes["resource"],
                embedding_dims["resource"],
                padding_idx=vocab_sizes["resource"] - 1,
            )
            self.gateway_id_emb = nn.Embedding(
                vocab_sizes["gateway_id"],
                embedding_dims["gateway"],
                padding_idx=vocab_sizes["gateway_id"] - 1,
            )
            self.chosen_target_emb = nn.Embedding(
                vocab_sizes["chosen_target"],
                embedding_dims["gateway"],
                padding_idx=vocab_sizes["chosen_target"] - 1,
            )
            self.object_type_emb = nn.Embedding(
                vocab_sizes["object_type"],
                embedding_dims["object_type"],
                padding_idx=vocab_sizes["object_type"] - 1,
            )

            event_in_dim = (
                num_event_numeric_features
                + embedding_dims["activity"]
                + embedding_dims["resource"]
                + 2 * embedding_dims["gateway"]
            )
            object_in_dim = embedding_dims["object_type"]
            current_dims = {"event": event_in_dim, "object": object_in_dim}

            self.encoder_convs = nn.ModuleList()
            self.norms = nn.ModuleList()

            edge_types = metadata[1]
            for layer_idx in range(num_layers):
                is_last = layer_idx == num_layers - 1
                out_dim = out_channels if is_last else hidden_channels
                concat = not is_last
                per_head = out_dim // heads if concat and (out_dim % heads == 0) else out_dim

                conv_dict = {}
                for edge_type in edge_types:
                    src_type, _, dst_type = edge_type
                    conv_dict[edge_type] = GATConv(
                        in_channels=(current_dims[src_type], current_dims[dst_type]),
                        out_channels=per_head,
                        heads=heads,
                        concat=concat,
                        dropout=dropout,
                        add_self_loops=(src_type == dst_type),
                    )
                self.encoder_convs.append(HeteroConv(conv_dict, aggr="sum"))

                next_dim = per_head * heads if concat else per_head
                self.norms.append(
                    nn.ModuleDict(
                        {
                            "event": nn.LayerNorm(next_dim),
                            "object": nn.LayerNorm(next_dim),
                        }
                    )
                )
                current_dims = {"event": next_dim, "object": next_dim}

            final_dim = current_dims["event"]
            if decoder_type == "directed_mlp":
                self.edge_decoder = nn.Sequential(
                    nn.Linear(final_dim * 3, final_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(final_dim, 1),
                )
            elif decoder_type == "dot":
                self.edge_decoder = None
            else:
                raise ValueError(f"Unsupported decoder_type: {decoder_type!r}")

        @staticmethod
        def _safe_embed(indices: torch.Tensor, layer: nn.Embedding) -> torch.Tensor:
            pad_idx = layer.padding_idx if layer.padding_idx is not None else 0
            cleaned = torch.where(indices < 0, torch.full_like(indices, pad_idx), indices)
            return layer(cleaned)

        def _prepare_inputs(self, x_dict: Dict[str, Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
            ev = x_dict["event"]
            event_x = torch.cat(
                [
                    ev["x_numeric"],
                    self._safe_embed(ev["activity_idx"], self.activity_emb),
                    self._safe_embed(ev["resource_idx"], self.resource_emb),
                    self._safe_embed(ev["gateway_id_idx"], self.gateway_id_emb),
                    self._safe_embed(ev["chosen_target_idx"], self.chosen_target_emb),
                ],
                dim=-1,
            )
            obj_x = self._safe_embed(x_dict["object"]["type_idx"], self.object_type_emb)
            return {"event": event_x, "object": obj_x}

        def encode(
            self,
            x_dict: Dict[str, Dict[str, torch.Tensor]],
            edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        ) -> Dict[str, torch.Tensor]:
            h = self._prepare_inputs(x_dict)
            for idx, (conv, norm_dict) in enumerate(zip(self.encoder_convs, self.norms)):
                h_next = conv(h, edge_index_dict)
                updated = {}
                for ntype, feat in h.items():
                    if ntype in h_next and h_next[ntype].numel() > 0:
                        out = norm_dict[ntype](h_next[ntype])
                        if idx < len(self.encoder_convs) - 1:
                            out = F.elu(out)
                            out = F.dropout(out, p=self.dropout, training=self.training)
                        updated[ntype] = out
                    else:
                        updated[ntype] = feat
                h = updated
            return h

        def decode_edges(
            self,
            z_dict: Dict[str, torch.Tensor],
            edge_label_index: torch.Tensor,
        ) -> torch.Tensor:
            z_src = z_dict["event"][edge_label_index[0]]
            z_tgt = z_dict["event"][edge_label_index[1]]
            if self.edge_decoder is not None:
                pair_feat = torch.cat([z_src, z_tgt, z_src * z_tgt], dim=-1)
                return self.edge_decoder(pair_feat).squeeze(-1)
            return (z_src * z_tgt).sum(dim=-1)

        def forward(
            self,
            x_dict: Dict[str, Dict[str, torch.Tensor]],
            edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
            edge_label_index: torch.Tensor,
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            z_dict = self.encode(x_dict, edge_index_dict)
            logits = self.decode_edges(z_dict, edge_label_index)
            return logits, z_dict

    return HeteroGATAutoencoder()


def create_homogeneous_baseline(
    in_channels: int,
    hidden_channels: int = 64,
    out_channels: int = 32,
    arch: str = "gat",
    heads: int = 2,
) -> Any:
    """Homogeneous GAT or GCN link-prediction baseline."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv

    class HomogeneousLinkPredictor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if arch == "gat":
                self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, concat=True)
                self.conv2 = GATConv(hidden_channels * heads, out_channels, heads=1, concat=False)
            elif arch == "gcn":
                self.conv1 = GCNConv(in_channels, hidden_channels)
                self.conv2 = GCNConv(hidden_channels, out_channels)
            else:
                raise ValueError(f"Unsupported arch {arch!r}. Use 'gat' or 'gcn'.")
            self.decoder = nn.Sequential(
                nn.Linear(out_channels * 3, out_channels),
                nn.ReLU(),
                nn.Linear(out_channels, 1),
            )

        def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
            h = F.elu(self.conv1(x, edge_index))
            return self.conv2(h, edge_index)

        def decode(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
            z_src = z[edge_label_index[0]]
            z_tgt = z[edge_label_index[1]]
            return self.decoder(torch.cat([z_src, z_tgt, z_src * z_tgt], dim=-1)).squeeze(-1)

    return HomogeneousLinkPredictor()

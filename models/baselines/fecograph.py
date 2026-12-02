"""
FeCoGraph -- Label-Aware Federated Graph Contrastive Learning for Few-Shot
Network Intrusion Detection  (Mao et al., IEEE TIFS, vol. 20, 2025)

Paper components implemented
----------------------------
Sec. IV-B1  Graph construction ......... to_line_graph()
Sec. IV-B2  Adaptive augmentation ...... AdaptiveAugmenter
                                         - Eq. 1-2 : centrality-based edge dropping
                                         - Eq. 3-5 : feature-dimension masking
Sec. IV-B3  Encoder / projector / cls .. FeCoGraph (2-layer GCN 64->32,
                                         projector 256, MLP classifier)
            Label-aware SupCon ......... FeCoGraph.supcon_loss       (Eq. 8-9)
            Joint objective ............ FeCoGraph.global_loss       (Eq. 12 / 17)
Sec. IV-B5  Personalized FL (Ditto) .... DittoClient + fedavg_aggregate
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import degree, scatter


def to_line_graph(edge_index: torch.Tensor) -> torch.Tensor:
    """Build the line graph L(G) of the traffic graph G (Sec. IV-B1)."""
    E = edge_index.size(1)
    dev = edge_index.device
    if E <= 1:
        return torch.empty(2, 0, dtype=torch.long, device=dev)

    endpoint = torch.cat([edge_index[0], edge_index[1]], dim=0)
    eid = torch.cat([torch.arange(E, device=dev), torch.arange(E, device=dev)], dim=0)

    order = torch.argsort(endpoint, stable=True)
    endpoint, eid = endpoint[order], eid[order]

    starts_flag = torch.ones_like(endpoint, dtype=torch.bool)
    starts_flag[1:] = endpoint[1:] != endpoint[:-1]
    starts = torch.nonzero(starts_flag).flatten()
    ends = torch.cat(
        [starts[1:], torch.tensor([endpoint.numel()], device=dev, dtype=torch.long)]
    )

    srcs, dsts = [], []
    for s, e in zip(starts.tolist(), ends.tolist()):
        ids = eid[s:e]
        k = ids.numel()
        if k < 2:
            continue
        a = ids.repeat_interleave(k)
        b = ids.repeat(k)
        m = a != b
        srcs.append(a[m])
        dsts.append(b[m])

    if not srcs:
        return torch.empty(2, 0, dtype=torch.long, device=dev)
    return torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0)


def _pagerank(edge_index: torch.Tensor, n: int, alpha: float = 0.85,
              iters: int = 20) -> torch.Tensor:
    if edge_index.numel() == 0:
        return torch.full((n,), 1.0 / n, device=edge_index.device)
    row, col = edge_index[0], edge_index[1]
    deg = scatter(torch.ones_like(row, dtype=torch.float), row,
                  dim=0, dim_size=n, reduce="sum").clamp_min(1.0)
    p = torch.full((n,), 1.0 / n, device=edge_index.device)
    for _ in range(iters):
        msg = p[col] / deg[col]
        p = (1.0 - alpha) / n + alpha * scatter(
            msg, row, dim=0, dim_size=n, reduce="sum"
        )
    return p


class AdaptiveAugmenter(nn.Module):
    """Two correlated views of the line graph via adaptive perturbation (Eqs. 1-5)."""

    def __init__(self, pe: float = 0.3, pf: float = 0.3,
                 p_cut: float = 0.8, centrality: str = "degree"):
        super().__init__()
        self.pe, self.pf, self.p_cut = pe, pf, p_cut
        self.centrality = centrality

    @torch.no_grad()
    def node_centrality(self, lg_ei: torch.Tensor, n: int) -> torch.Tensor:
        if lg_ei.numel() == 0:
            return torch.ones(n, device=lg_ei.device)
        if self.centrality == "degree":
            c = degree(lg_ei[0], num_nodes=n, dtype=torch.float)
        elif self.centrality == "pagerank":
            c = _pagerank(lg_ei, n)
        else:
            raise ValueError(f"unknown centrality: {self.centrality}")
        c = c / (c.max() + 1e-12)
        return c + 1e-8

    @torch.no_grad()
    def drop_edges(self, lg_ei: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        if lg_ei.numel() == 0:
            return lg_ei
        w = 0.5 * (c[lg_ei[0]] + c[lg_ei[1]])
        s = torch.log(w)
        s_max, s_avg = s.max(), s.mean()
        denom = (s_max - s_avg).clamp_min(1e-8)
        p = ((s_max - s) / denom * self.pe).clamp_(0.0, self.p_cut)
        keep = torch.rand_like(p) > p
        return lg_ei[:, keep]

    @torch.no_grad()
    def mask_features(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        w = (x.abs() * c.unsqueeze(-1)).sum(dim=0)
        s = torch.log(w + 1e-8)
        s_max, s_avg = s.max(), s.mean()
        denom = (s_max - s_avg).clamp_min(1e-8)
        p = ((s_max - s) / denom * self.pf).clamp_(0.0, self.p_cut)
        m = torch.bernoulli(1.0 - p)
        return x * m.unsqueeze(0)

    def forward(self, x: torch.Tensor, lg_ei: torch.Tensor):
        c = self.node_centrality(lg_ei, x.size(0))
        return self.mask_features(x, c), self.drop_edges(lg_ei, c)


@dataclass
class ClientData:
    """Local traffic graph of one client (edge = flow, node = host IP)."""
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    y: Optional[torch.Tensor] = None
    _lg: Optional[torch.Tensor] = field(default=None, repr=False, compare=False)

    def line_graph(self) -> torch.Tensor:
        if self._lg is None:
            self._lg = to_line_graph(self.edge_index)
        return self._lg

    def to(self, device) -> "ClientData":
        return ClientData(
            self.edge_index.to(device),
            self.edge_attr.to(device),
            None if self.y is None else self.y.to(device),
        )


@dataclass
class FeCoGraphConfig:
    in_dim: int = 15
    hidden1: int = 64
    hidden2: int = 32
    proj_dim: int = 256
    num_classes: int = 10
    dropout: float = 0.2
    tau: float = 0.3
    lambda_ce: float = 0.5
    pe: float = 0.3
    pf: float = 0.3
    p_cut: float = 0.8
    centrality: str = "degree"
    max_contrast: Optional[int] = 2048


class FeCoGraph(nn.Module):
    """2-layer GCN encoder + 2-layer MLP projector + MLP classifier."""

    def __init__(self, cfg: FeCoGraphConfig):
        super().__init__()
        self.cfg = cfg

        self.gcn1 = GCNConv(cfg.in_dim, cfg.hidden1)
        self.gcn2 = GCNConv(cfg.hidden1, cfg.hidden2)

        self.projector = nn.Sequential(
            nn.Linear(cfg.hidden2, cfg.proj_dim),
            nn.ELU(),
            nn.Linear(cfg.proj_dim, cfg.proj_dim),
        )

        self.classifier = nn.Sequential(
            nn.Linear(cfg.hidden2, cfg.hidden2),
            nn.ReLU(),
            nn.Linear(cfg.hidden2, cfg.num_classes),
        )

        self.augmenter = AdaptiveAugmenter(
            cfg.pe, cfg.pf, cfg.p_cut, cfg.centrality
        )
        self.dropout = cfg.dropout
        self.tau = cfg.tau
        self.lambda_ce = cfg.lambda_ce
        self.max_contrast = cfg.max_contrast
        self.last_terms: Dict[str, torch.Tensor] = {}

    def encode(self, x: torch.Tensor, lg_ei: torch.Tensor) -> torch.Tensor:
        """Eqs. 6-7 (message passing) on the line graph -> node embeddings h."""
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.gcn1(x, lg_ei))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.gcn2(h, lg_ei)

    def predict(self, data: ClientData) -> torch.Tensor:
        """Flow-level logits from the clean (un-augmented) line graph."""
        h = self.encode(data.edge_attr.float(), data.line_graph())
        return self.classifier(h)

    def forward(self, data: Optional[ClientData] = None, edge_index=None,
                edge_attr=None, y=None, **kwargs) -> torch.Tensor:
        if isinstance(data, torch.Tensor):
            if edge_attr is None:
                raise ValueError("edge_attr is required when calling FeCoGraph(x, edge_index, edge_attr)")
            data = ClientData(edge_index, edge_attr, y)
        elif data is None:
            data = ClientData(edge_index, edge_attr, y)
        return self.predict(data)

    def ce_loss(self, data: ClientData) -> torch.Tensor:
        assert data.y is not None, "labels required for CE loss"
        return F.cross_entropy(self.predict(data), data.y)

    def supcon_loss(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n = z.size(0)
        if n < 4:
            return z.new_zeros(())
        if self.max_contrast is not None and n > self.max_contrast:
            idx = torch.randperm(n, device=z.device)[: self.max_contrast]
            z, y = z[idx], y[idx]
            n = z.size(0)

        sim = (z @ z.t()) / self.tau
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        pos = (y[:, None] == y[None, :]) & (~eye)
        counts = pos.sum(dim=1)
        valid = counts > 0
        if not valid.any():
            return z.new_zeros(())

        exp_sim = torch.exp(sim) * (~eye).to(sim.dtype)
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-12))
        mean_pos = (pos.to(sim.dtype) * log_prob).sum(dim=1)[valid] / counts[valid].to(sim.dtype)
        return -mean_pos.mean()

    def global_loss(self, data: ClientData) -> torch.Tensor:
        assert data.y is not None
        lg_ei = data.line_graph()
        x = data.edge_attr.float()

        logits = self.classifier(self.encode(x, lg_ei))

        x1, ei1 = self.augmenter(x, lg_ei)
        x2, ei2 = self.augmenter(x, lg_ei)
        z1 = F.normalize(self.projector(self.encode(x1, ei1)), dim=-1)
        z2 = F.normalize(self.projector(self.encode(x2, ei2)), dim=-1)
        z = torch.cat([z1, z2], dim=0)
        y2 = torch.cat([data.y, data.y], dim=0)

        l_sup = self.supcon_loss(z, y2)
        l_ce = F.cross_entropy(logits, data.y)
        total = (1.0 - self.lambda_ce) * l_sup + self.lambda_ce * l_ce

        self.last_terms = {"loss": total.detach(),
                           "supcon": l_sup.detach(),
                           "ce": l_ce.detach()}
        return total


@dataclass
class FLConfig:
    rounds: int = 100
    local_epochs: int = 5
    personal_epochs: int = 5
    lr_local: float = 1e-3
    lr_personal: float = 1e-3
    mu: float = 0.1
    clients_per_round: Optional[int] = None
    device: str = "cpu"
    seed: int = 0


class DittoClient:
    """Each client keeps a private personalized model theta_k (Ditto, Eq. 15)."""

    def __init__(self, data: ClientData, model_cfg: FeCoGraphConfig,
                 fl_cfg: FLConfig, client_id: int = 0):
        self.data = data
        self.fl = fl_cfg
        self.id = client_id
        self.personal = FeCoGraph(model_cfg)

    def local_update(self, global_model: FeCoGraph) -> Dict[str, torch.Tensor]:
        dev = self.fl.device
        data = self.data.to(dev)

        w = copy.deepcopy(global_model).to(dev)
        w.train()
        opt = torch.optim.Adam(w.parameters(), lr=self.fl.lr_local)
        for _ in range(self.fl.local_epochs):
            opt.zero_grad()
            loss = w.global_loss(data)
            loss.backward()
            opt.step()

        theta = self.personal.to(dev)
        theta.train()
        opt2 = torch.optim.Adam(theta.parameters(), lr=self.fl.lr_personal)
        w_ref = {k: v.detach() for k, v in global_model.state_dict().items()}
        for _ in range(self.fl.personal_epochs):
            opt2.zero_grad()
            ce = theta.ce_loss(data)
            reg = sum(
                ((p - w_ref[k].to(p.device)) ** 2).sum()
                for k, p in theta.named_parameters()
            )
            (ce + 0.5 * self.fl.mu * reg).backward()
            opt2.step()

        ws = w.state_dict()
        gs = global_model.state_dict()
        return {k: (ws[k] - gs[k]).detach().cpu() for k in gs}

    @torch.no_grad()
    def evaluate_personal(self) -> float:
        theta = self.personal.to(self.fl.device).eval()
        data = self.data.to(self.fl.device)
        pred = theta.predict(data).argmax(dim=-1)
        return (pred == data.y).float().mean().item()


@torch.no_grad()
def fedavg_aggregate(global_model: FeCoGraph,
                     deltas: Sequence[Dict[str, torch.Tensor]]) -> None:
    sd = global_model.state_dict()
    for k in sd:
        stacked = torch.stack([d[k] for d in deltas], dim=0)
        sd[k] = sd[k] + stacked.mean(dim=0).to(sd[k].device)
    global_model.load_state_dict(sd)

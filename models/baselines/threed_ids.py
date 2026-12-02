"""
3D-IDS: Doubly Disentangled Dynamic Intrusion Detection
=======================================================
Paper-faithful PyTorch reconstruction of Qiu et al., KDD 2023
(arXiv:2307.11079v3).

Contents
--------
    §3.1/3.2  EdgeConstructor, build_sparse_M
    §4.1      SMTStatisticalDisentangler         (Eqs. 3–7)
    §4.2      RepresentationalDisentangler       (Eqs. 8–11)
    §4.3      MultiLayerPMDiffusion              (Eqs. 12–17)
    §4.4      TwoStageClassifier, three_d_ids_loss (Eqs. 18–20)
    model     ThreeD_IDS
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.utils import scatter
except ImportError:
    def scatter(src, index, dim=0, dim_size=None, reduce="mean"):
        assert dim == 0
        if dim_size is None:
            dim_size = int(index.max()) + 1
        out_shape = (dim_size,) + src.shape[1:]
        out = torch.zeros(out_shape, dtype=src.dtype, device=src.device)
        cnt = torch.zeros(dim_size, 1, dtype=src.dtype, device=src.device)
        idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
        out.scatter_add_(0, idx, src)
        cnt.scatter_add_(0, index.view(-1, 1),
                         torch.ones(index.numel(), 1, dtype=src.dtype, device=src.device))
        if reduce == "mean":
            out = out / cnt.clamp(min=1)
        return out

try:
    import z3
    _HAS_Z3 = True
except ImportError:
    _HAS_Z3 = False


def minmax_normalize(F_np: np.ndarray) -> np.ndarray:
    lo, hi = F_np.min(axis=-1, keepdims=True), F_np.max(axis=-1, keepdims=True)
    rng = np.maximum(hi - lo, 1e-12)
    return (F_np - lo) / rng


def build_sparse_M(edge_index: torch.Tensor, num_nodes: int,
                   edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Incidence operator M with M^T M = D - A (paper §4.3). Shape: [E, N]."""
    E = edge_index.size(1)
    if E == 0:
        return torch.zeros(0, num_nodes, device=edge_index.device).to_sparse()
    u, v = edge_index[0], edge_index[1]
    w = (torch.ones(E, device=edge_index.device) if edge_weight is None
         else edge_weight)
    w = w.clamp(min=1e-8).sqrt()
    rows = torch.cat([torch.arange(E, device=u.device)] * 2)
    cols = torch.cat([u, v])
    vals = torch.cat([-w, w])
    return torch.sparse_coo_tensor(
        torch.stack([rows, cols]), vals, (E, num_nodes), check_invariants=False
    ).coalesce()


@dataclass
class FlowRecord:
    src_ip: str
    src_port: int
    dst_ip: str
    dst_port: int
    t: float
    dt: float
    F: np.ndarray
    label_bin: int = 0
    label_multi: int = 0


class EdgeConstructor:
    """Builds edges E_ij(t) = (v_i, l_i, v_j, l_j, t, dt, F_ij(t)) [Eq. 2]."""

    def __init__(self, router_ips: Sequence[str] = ("192.168.0.1",),
                 stable_conn_threshold: int = 50):
        self.router_ips = set(router_ips)
        self.stable_conn_threshold = stable_conn_threshold
        self.node2id: Dict[Tuple[str, int], int] = {}
        self.conn_count: Dict[str, int] = {}

    def _node(self, ip: str, port: int) -> int:
        key = (ip, port)
        if key not in self.node2id:
            self.node2id[key] = len(self.node2id)
        self.conn_count[ip] = self.conn_count.get(ip, 0) + 1
        return self.node2id[key]

    def _layer(self, ip: str) -> int:
        if ip in self.router_ips:
            return 1
        return 1 if self.conn_count.get(ip, 0) >= self.stable_conn_threshold else 0

    def __call__(self, flows: Sequence[FlowRecord]):
        edge_index, F_np, ts, dts, l_i, l_j = [], [], [], [], [], []
        y_bin, y_multi = [], []
        for f in flows:
            u = self._node(f.src_ip, f.src_port)
            v = self._node(f.dst_ip, f.dst_port)
            edge_index.append([u, v])
            F_np.append(f.F)
            ts.append(f.t); dts.append(f.dt)
            l_i.append(self._layer(f.src_ip))
            l_j.append(self._layer(f.dst_ip))
            y_bin.append(f.label_bin); y_multi.append(f.label_multi)
        return dict(
            edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
            F=np.stack(F_np),
            t=torch.tensor(ts, dtype=torch.float32),
            dt=torch.tensor(dts, dtype=torch.float32),
            l_i=torch.tensor(l_i, dtype=torch.long),
            l_j=torch.tensor(l_j, dtype=torch.long),
            y_bin=torch.tensor(y_bin, dtype=torch.float32),
            y_multi=torch.tensor(y_multi, dtype=torch.long),
            num_nodes=len(self.node2id),
        )


class SMTStatisticalDisentangler:
    """Per-edge statistical disentanglement (Eqs. 3–7; exact z3 or analytic)."""

    def __init__(self, W_min=0.0, W_max=1.0, B=1.0,
                 use_smt=False, cache_round=4):
        self.W_min, self.W_max, self.B = W_min, W_max, B
        self.use_smt = use_smt and _HAS_Z3
        self.cache_round = cache_round
        self._cache: Dict[Tuple, np.ndarray] = {}

    def _solve_smt(self, f: np.ndarray) -> np.ndarray:
        N = len(f)
        if N < 3:
            return np.ones(N)
        opt = z3.Optimize()
        w = [z3.Real(f"w_{i}") for i in range(N)]
        for i in range(N):
            opt.add(w[i] >= self.W_min, w[i] <= self.W_max)
        opt.add(z3.Sum([w[i] * float(f[i]) for i in range(N)]) <= self.B)
        for i in range(N - 1):
            opt.add(w[i] * float(f[i]) <= w[i + 1] * float(f[i + 1]))
        for i in range(1, N - 1):
            opt.add(2 * w[i] * float(f[i])
                    <= w[i - 1] * float(f[i - 1]) + w[i + 1] * float(f[i + 1]))
        obj = w[N - 1] * float(f[N - 1]) - w[0] * float(f[0])
        for i in range(1, N - 1):
            obj += (2 * w[i] * float(f[i])
                    - w[i - 1] * float(f[i - 1])
                    - w[i + 1] * float(f[i + 1]))
        opt.maximize(obj)
        if opt.check() == z3.sat:
            mdl = opt.model()
            try:
                return np.array([float(mdl[wi].as_fraction()) for wi in w])
            except Exception:
                return np.array([float(mdl[wi].as_decimal(10)) for wi in w])
        return np.ones(N)

    def _solve_analytic(self, f: np.ndarray) -> np.ndarray:
        N = len(f)
        d = np.linspace(0.0, self.B, N)
        w = np.where(f > 1e-12, d / np.maximum(f, 1e-12), self.W_max)
        return np.clip(w, self.W_min, self.W_max)

    def __call__(self, F_np: np.ndarray) -> np.ndarray:
        f = minmax_normalize(F_np[None, :])[0]
        key = tuple(np.round(f, self.cache_round).tolist())
        if key not in self._cache:
            self._cache[key] = (self._solve_smt(f) if self.use_smt
                                else self._solve_analytic(f))
        return self._cache[key] * f

    def batch(self, F_np: np.ndarray) -> np.ndarray:
        return np.stack([self(F_np[i]) for i in range(F_np.shape[0])])


class RepresentationalDisentangler(nn.Module):
    """Representational disentanglement (Eqs. 8–11)."""

    def __init__(self, edge_in: int, hidden: int, l_dis_mode: str = "paper"):
        super().__init__()
        self.hidden = hidden
        self.l_dis_mode = l_dis_mode
        self.time_enc = nn.Sequential(nn.Linear(2, hidden), nn.ReLU())
        self.layer_emb = nn.Embedding(2, hidden)
        self.msg = nn.GRUCell(5 * hidden + edge_in, hidden)
        self.mem = nn.GRUCell(hidden, hidden)

    def forward(self, h_ij, edge_index, t, dt, l_i, l_j,
                x_prev, m_prev, num_nodes):
        u, v = edge_index[0], edge_index[1]
        m_u, m_v = m_prev[u], m_prev[v]
        te = self.time_enc(torch.stack([t, dt], dim=-1))
        leu = self.layer_emb(l_i.clamp(0, 1))
        lev = self.layer_emb(l_j.clamp(0, 1))

        c_u = self.msg(torch.cat([m_u, m_v, te, leu, lev, h_ij], -1), m_u)
        c_v = self.msg(torch.cat([m_v, m_u, te, lev, leu, h_ij], -1), m_v)

        c = (scatter(c_u, u, dim=0, dim_size=num_nodes, reduce="mean")
             + scatter(c_v, v, dim=0, dim_size=num_nodes, reduce="mean"))
        m_t = self.mem(c, m_prev)
        x_t = x_prev + m_t

        if self.l_dis_mode == "paper":
            I = torch.eye(x_t.size(0), device=x_t.device)
            L_dis = 0.5 * torch.norm(x_t @ x_prev.t() - I, p="fro") ** 2
        else:
            I = torch.eye(x_t.size(1), device=x_t.device)
            L_dis = 0.5 * torch.norm(x_t.t() @ x_prev - I, p="fro") ** 2
        return x_t, m_t, L_dis


class MultiLayerPMDiffusion(nn.Module):
    """Multi-layer Perona–Malik anisotropic diffusion (Eqs. 12–17)."""

    def __init__(self, dim: int, tau: float = 1.0, rk_order: int = 4):
        super().__init__()
        self.dim, self.tau, self.rk_order = dim, tau, rk_order
        self.K = nn.Linear(dim, dim, bias=False)
        self.time_phi = nn.Sequential(nn.Linear(1, dim), nn.ReLU())
        self.s_mlp = nn.Sequential(
            nn.Linear(2 + dim, dim), nn.ReLU(), nn.Linear(dim, 1))

    def layer_temporal_coeff(self, l_i, l_j, t, t_ij) -> torch.Tensor:
        phi = self.time_phi((t - t_ij).unsqueeze(-1))
        inp = torch.cat([l_i.float().unsqueeze(-1),
                         l_j.float().unsqueeze(-1), phi], -1)
        return torch.sigmoid(self.s_mlp(inp)).squeeze(-1)

    def _rhs(self, X, M, MT, S):
        KX = X @ self.K.weight.t()
        Z = torch.sparse.mm(M, KX)
        R = torch.exp(-Z.abs()) * Z
        R = S.unsqueeze(-1) * R
        dX = torch.sparse.mm(MT, R) @ self.K.weight.t()
        return -dX

    def forward(self, X, M, MT, S):
        tau = self.tau
        if self.rk_order == 1:
            return X + tau * self._rhs(X, M, MT, S)
        if self.rk_order == 2:
            k1 = self._rhs(X, M, MT, S)
            k2 = self._rhs(X + 0.5 * tau * k1, M, MT, S)
            return X + tau * k2
        k1 = self._rhs(X, M, MT, S)
        k2 = self._rhs(X + 0.5 * tau * k1, M, MT, S)
        k3 = self._rhs(X + 0.5 * tau * k2, M, MT, S)
        k4 = self._rhs(X + tau * k3, M, MT, S)
        return X + (tau / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


class TwoStageClassifier(nn.Module):
    """Two heads (§4.4): first MLP benign-vs-attack, second MLP attack type."""

    def __init__(self, in_dim, hidden, num_classes):
        super().__init__()
        self.bin = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2))
        self.multi = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                   nn.Linear(hidden, num_classes))

    def forward(self, z):
        return self.bin(z), self.multi(z)


def three_d_ids_loss(bin_logits, multi_logits, y_bin, y_multi,
                     L_dis, L_smooth, alpha=1.0, beta=1.0,
                     class_weights=None):
    p = F.softmax(bin_logits, -1)
    p_att = p[:, 1].clamp(1e-8, 1 - 1e-8)
    p_nor = p[:, 0].clamp(1e-8, 1 - 1e-8)
    y = y_bin.float()
    L_att = -(torch.log(1 - p_nor) + torch.log(p_att))
    L_ben = -(torch.log(p_nor) + torch.log(1 - p_att))
    L_bin = (y * L_att + (1 - y) * L_ben).mean()
    L_multi = F.cross_entropy(multi_logits, y_multi, weight=class_weights)
    L_int = L_bin + L_multi
    L = L_int + alpha * L_smooth + beta * L_dis
    return L, dict(L_int=float(L_int), L_bin=float(L_bin),
                   L_multi=float(L_multi), L_dis=float(L_dis),
                   L_smooth=float(L_smooth))


class ThreeD_IDS(nn.Module):
    """Complete 3D-IDS as described in Qiu et al., KDD 2023."""

    def __init__(self, edge_dim: int = 15, hidden: int = 32, num_classes: int = 10,
                 W_min=0.0, W_max=1.0, B=1.0,
                 tau=1.0, rk_order=2, use_smt=False,
                 l_dis_mode="features"):
        super().__init__()
        self.stat = SMTStatisticalDisentangler(W_min, W_max, B, use_smt=use_smt)
        self.edge_proj = nn.Linear(edge_dim, hidden)
        self.rep = RepresentationalDisentangler(edge_in=hidden, hidden=hidden,
                                                l_dis_mode=l_dis_mode)
        self.diff = MultiLayerPMDiffusion(hidden, tau=tau, rk_order=rk_order)
        self.clf = TwoStageClassifier(in_dim=3 * hidden, hidden=hidden,
                                      num_classes=num_classes)
        self.hidden = hidden
        self.num_classes = num_classes
        self.last_aux_loss = None

    def forward_batch(self, batch: dict,
                      x_state: torch.Tensor,
                      m_state: torch.Tensor,
                      X_prev_state: Optional[torch.Tensor],
                      num_nodes_global: int):
        edge_index = batch["edge_index"]
        device = edge_index.device

        if edge_index.numel() == 0:
            return None, x_state, m_state, X_prev_state

        uniq = torch.unique(edge_index.flatten())
        g2l = torch.full((num_nodes_global,), -1, dtype=torch.long, device=device)
        g2l[uniq] = torch.arange(uniq.numel(), device=device)
        edge_local = g2l[edge_index]
        n_local = uniq.numel()

        x_prev = x_state[uniq]
        m_prev = m_state[uniq]
        X_prev = X_prev_state[uniq] if X_prev_state is not None else None

        h_np = self.stat.batch(batch["F"])
        h = self.edge_proj(torch.as_tensor(h_np, dtype=torch.float32, device=device))

        x_local, m_local, L_dis = self.rep(
            h, edge_local, batch["t"], batch["dt"],
            batch["l_i"], batch["l_j"], x_prev, m_prev, n_local)

        x_state = x_state.clone(); x_state[uniq] = x_local
        m_state = m_state.clone(); m_state[uniq] = m_local

        M = build_sparse_M(edge_local, n_local, batch.get("edge_weight"))
        MT = M.t().coalesce()
        S = self.diff.layer_temporal_coeff(
            batch["l_i"], batch["l_j"], batch["t"], batch["t"] - batch["dt"])
        X_local = self.diff(x_local, M, MT, S)

        if X_prev_state is None:
            X_prev_state = torch.zeros(num_nodes_global, self.hidden, device=device)
        X_new_state = X_prev_state.clone()
        X_new_state[uniq] = X_local

        L_smooth = ((X_local - X_prev if X_prev is not None else
                     torch.zeros_like(X_local)) ** 2).sum()

        u, v = edge_local
        z = torch.cat([X_local[u], X_local[v], h], dim=-1)
        bin_logits, multi_logits = self.clf(z)
        return (bin_logits, multi_logits, L_dis, L_smooth), \
               x_state, m_state, X_new_state

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor, **kwargs) -> torch.Tensor:
        """Snapshot-level edge classification forward pass."""
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            self.last_aux_loss = None
            return edge_attr.new_zeros(0, self.num_classes)
        dev = edge_attr.device
        n_glob = max(int(edge_index.max().item()) + 1, x.size(0) if x is not None else 1)
        uniq = torch.unique(edge_index.flatten())
        g2l = torch.full((n_glob,), -1, dtype=torch.long, device=dev)
        g2l[uniq] = torch.arange(uniq.numel(), device=dev)
        edge_local = g2l[edge_index]
        n_local = int(uniq.numel())

        h_np = self.stat.batch(edge_attr.detach().cpu().numpy())
        h = self.edge_proj(torch.as_tensor(h_np, dtype=torch.float32, device=dev))
        M = build_sparse_M(edge_local, n_local, None).to(dev)
        MT = M.t().coalesce()
        t_vec = edge_attr[:, 4].clamp(min=0.0)
        l_i = torch.zeros(edge_index.size(1), dtype=torch.long, device=dev)
        l_j = torch.ones(edge_index.size(1), dtype=torch.long, device=dev)
        x_prev = torch.zeros(n_local, self.hidden, device=dev)
        m_prev = torch.zeros(n_local, self.hidden, device=dev)
        x_local, _, l_dis = self.rep(h, edge_local, t_vec, t_vec, l_i, l_j, x_prev, m_prev, n_local)
        S = self.diff.layer_temporal_coeff(l_i, l_j, t_vec, torch.zeros_like(t_vec))
        X_local = self.diff(x_local, M, MT, S)
        u, v = edge_local
        z = torch.cat([X_local[u], X_local[v], h], dim=-1)
        _, multi_logits = self.clf(z)
        self.last_aux_loss = 0.05 * l_dis
        return multi_logits


PeronaMalikDiffusionConv = MultiLayerPMDiffusion
